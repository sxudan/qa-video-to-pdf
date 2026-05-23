"""Optional extractor - fully offline (local OCR + heuristic parser).

No network, no API key, no cost. The trade-off is that structure is decided
by rule-based heuristics in :mod:`qa_pipeline.qa_text_parser` rather than by a
language model, so it relies on the video using explicit "Answer:" /
"Explanation:" style labels.
"""

from __future__ import annotations

from ..config import OCRConfig
from ..models import Frame, FrameExtraction
from ..ocr_engines import OCREngine
from ..qa_text_parser import parse_frame_text
from .base import BaseExtractor


class OCROfflineExtractor(BaseExtractor):
    """Local OCR for text + a rule-based heuristic parser for structure."""

    def __init__(self, ocr_engine: OCREngine, ocr_config: OCRConfig) -> None:
        super().__init__(max_workers=ocr_config.max_workers)
        self.ocr_engine = ocr_engine

    def extract_frame(self, frame: Frame) -> FrameExtraction:
        """OCR the frame locally, then parse it with heuristics."""
        lines = self.ocr_engine.read_lines(frame.path)
        parsed = parse_frame_text(lines)
        return FrameExtraction(
            frame=frame,
            kind=str(parsed["kind"]),
            question=str(parsed["question"]),
            options=list(parsed["options"]),  # type: ignore[arg-type]
            answer=str(parsed["answer"]),
            explanation=str(parsed["explanation"]),
            raw_text=str(parsed["raw_text"]),
        )
