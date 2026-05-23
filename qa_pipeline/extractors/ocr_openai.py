"""Default extractor - local OCR, then OpenAI structures the raw text.

This is the cost-efficient path: the image never leaves the machine. Only
the OCR'd *text* is sent to OpenAI, which is far cheaper than sending images
to a vision model, while still letting a capable model handle layout
understanding and tidy up small OCR errors.
"""

from __future__ import annotations

from typing import List

from ..config import OpenAIConfig
from ..logging_utils import get_logger
from ..models import Frame, FrameExtraction
from ..ocr_engines import OCREngine
from .base import BaseExtractor
from .openai_client import build_client
from .prompts import (
    BULK_TEXT_SYSTEM_PROMPT,
    BULK_TEXT_USER_PROMPT_HEADER,
    TEXT_SYSTEM_PROMPT,
    TEXT_USER_PROMPT_TEMPLATE,
)
from .response_parsing import parse_bulk_qa_json, parse_qa_json

logger = get_logger(__name__)


class OCROpenAIExtractor(BaseExtractor):
    """Local OCR for text + an OpenAI text model for structure.

    Defaults to a single bulk API call covering every non-empty frame.
    Falls back to per-frame calls if the bulk response is unusable.
    Set ``bulk=False`` to force the original per-frame path.
    """

    def __init__(
        self,
        ocr_engine: OCREngine,
        config: OpenAIConfig,
        *,
        bulk: bool = True,
        bulk_batch_size: int = 20,
    ) -> None:
        super().__init__(max_workers=config.max_workers)
        self.ocr_engine = ocr_engine
        self.config = config
        self.bulk = bulk
        self.bulk_batch_size = max(2, bulk_batch_size)
        self._client = build_client(config)

    # -- bulk path --------------------------------------------------------

    def extract_all(self, frames: List[Frame]) -> List[FrameExtraction]:
        if not self.bulk or len(frames) < 2:
            return super().extract_all(frames)

        # OCR every frame locally first (cheap, sequential because EasyOCR
        # holds one shared Reader).
        ocr_texts = [self.ocr_engine.read_text(f.path).strip() for f in frames]

        # Split: frames with text go to OpenAI; empties skip.
        nonempty_frames: List[Frame] = []
        nonempty_texts: List[str] = []
        empty_results: dict[int, FrameExtraction] = {}
        for frame, text in zip(frames, ocr_texts):
            if text:
                nonempty_frames.append(frame)
                nonempty_texts.append(text)
            else:
                logger.debug("Frame %d: OCR produced no text", frame.index)
                empty_results[frame.index] = FrameExtraction(frame=frame, kind="other")

        # Chunk into bounded bulk calls so any single timeout/parse failure
        # only loses one batch (which then falls back to per-frame).
        batch_size = self.bulk_batch_size
        num_batches = (len(nonempty_frames) + batch_size - 1) // batch_size
        logger.info(
            "Bulk extracting %d frame(s) in %d API call(s) of up to %d each",
            len(nonempty_frames), num_batches, batch_size,
        )

        bulk_results: List[FrameExtraction] = []
        for i in range(0, len(nonempty_frames), batch_size):
            batch_frames = nonempty_frames[i:i + batch_size]
            batch_texts = nonempty_texts[i:i + batch_size]
            bulk_results.extend(self._call_bulk(batch_frames, batch_texts))

        # Reassemble in original input order.
        by_index = {ex.frame.index: ex for ex in bulk_results}
        by_index.update(empty_results)
        return [by_index[f.index] for f in frames]

    def _call_bulk(
        self, frames: List[Frame], texts: List[str]
    ) -> List[FrameExtraction]:
        prompt = BULK_TEXT_USER_PROMPT_HEADER.format(n=len(frames))
        for i, text in enumerate(texts):
            prompt += f"===== FRAME {i} =====\n{text}\n\n"

        try:
            response = self._client.chat.completions.create(
                model=self.config.model,
                response_format={"type": "json_object"},
                temperature=0,
                messages=[
                    {"role": "system", "content": BULK_TEXT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content or "{}"
        except Exception as exc:  # noqa: BLE001 - one-call failure must fall back
            logger.warning("Bulk API call failed (%s); falling back to per-frame", exc)
            return super().extract_all(frames)

        parsed = parse_bulk_qa_json(frames, content)
        if parsed is None:
            logger.info("Falling back to per-frame extraction")
            return super().extract_all(frames)

        # Backfill raw_text when the model dropped it.
        for ex, text in zip(parsed, texts):
            if not ex.raw_text:
                ex.raw_text = text
        return parsed

    # -- single-frame path (also used by the fallback) --------------------

    def extract_frame(self, frame: Frame) -> FrameExtraction:
        """OCR the frame locally, then ask OpenAI to structure the text."""
        ocr_text = self.ocr_engine.read_text(frame.path).strip()
        if not ocr_text:
            logger.debug("Frame %d: OCR produced no text", frame.index)
            return FrameExtraction(frame=frame, kind="other")

        response = self._client.chat.completions.create(
            model=self.config.model,
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": TEXT_SYSTEM_PROMPT},
                {"role": "user",
                 "content": TEXT_USER_PROMPT_TEMPLATE.format(ocr_text=ocr_text)},
            ],
        )
        content = response.choices[0].message.content or "{}"
        extraction = parse_qa_json(frame, content)
        # Preserve the original OCR text if the model dropped it.
        if not extraction.raw_text:
            extraction.raw_text = ocr_text
        return extraction
