"""Pipeline orchestrator - wires the four stages together.

This is the single entry point most callers need:

    from qa_pipeline import Config, QAVideoPipeline

    pipeline = QAVideoPipeline(Config.from_env())
    result = pipeline.run("quiz.mp4", "quiz.pdf")

The extractor is injectable, which keeps the pipeline testable (pass a fake
extractor) and makes swapping the VLM backend a one-line change.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import List, Optional

from .config import Config
from .extractors import BaseExtractor, build_extractor
from .frames import FrameExtractor
from .logging_utils import get_logger
from .models import Frame, FrameExtraction, QAItem
from .pairing import QAPairer
from .pdf_renderer import PDFRenderer

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """Everything the pipeline produced - handy for tests and callers."""

    frames: List[Frame]
    extractions: List[FrameExtraction]
    items: List[QAItem]
    pdf_path: str
    json_path: Optional[str] = None


class QAVideoPipeline:
    """End-to-end: quiz video in, student-friendly PDF out."""

    def __init__(self, config: Config, extractor: Optional[BaseExtractor] = None) -> None:
        self.config = config
        self._frame_extractor = FrameExtractor(config.frames)
        self._pairer = QAPairer()
        # Dependency injection: by default the factory picks the extractor for
        # the configured backend, but callers (and tests) may supply any
        # BaseExtractor implementation directly.
        self._extractor = extractor or build_extractor(config)

    def run(
        self,
        video_path: str,
        output_pdf: str,
        *,
        title: str = "Practice Questions",
        work_dir: Optional[str] = None,
        keep_frames: bool = False,
        json_path: Optional[str] = None,
        clean_work_dir: bool = False,
    ) -> PipelineResult:
        """Run the full pipeline and return a :class:`PipelineResult`.

        Args:
            video_path:  source quiz video.
            output_pdf:  where to write the final PDF.
            title:       heading shown at the top of the PDF.
            work_dir:    directory for intermediate frames; a temp dir is used
                         (and cleaned up) when omitted.
            keep_frames: keep the extracted frame images instead of deleting.
            json_path:   if set, also write the structured Q&A as JSON.
        """
        owns_work_dir = work_dir is None
        work_dir = work_dir or tempfile.mkdtemp(prefix="qa_frames_")

        if clean_work_dir and not owns_work_dir and os.path.isdir(work_dir):
            _safe_wipe_dir(work_dir)

        os.makedirs(work_dir, exist_ok=True)

        try:
            logger.info("Stage 1/4  Extracting unique frames")
            frames = self._frame_extractor.extract(video_path, work_dir)

            logger.info("Stage 2/4  Reading text from frames")
            extractions = self._extractor.extract_all(frames)

            logger.info("Stage 3/4  Pairing questions with answers")
            items = self._pairer.pair(extractions)
            if not items:
                raise RuntimeError(
                    "No questions were recovered from the video. Check the "
                    "extracted frames in the work directory."
                )

            logger.info("Stage 4/4  Rendering PDF")
            os.makedirs(os.path.dirname(os.path.abspath(output_pdf)), exist_ok=True)
            PDFRenderer(title=title).render(items, output_pdf)

            written_json = self._maybe_write_json(items, json_path)
            return PipelineResult(
                frames=frames,
                extractions=extractions,
                items=items,
                pdf_path=output_pdf,
                json_path=written_json,
            )
        finally:
            if owns_work_dir and not keep_frames:
                shutil.rmtree(work_dir, ignore_errors=True)
            elif keep_frames:
                logger.info("Intermediate frames kept in: %s", work_dir)

    @staticmethod
    def _maybe_write_json(items: List[QAItem], json_path: Optional[str]) -> Optional[str]:
        """Optionally persist the structured Q&A (reusable by other tools)."""
        if not json_path:
            return None
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump([item.to_dict() for item in items], fh,
                      indent=2, ensure_ascii=False)
        logger.info("Wrote structured Q&A JSON -> %s", json_path)
        return json_path


def _safe_wipe_dir(path: str) -> None:
    """Delete every file/subdir inside `path`, but refuse risky targets.

    Refuses to touch the filesystem root, the user's home directory, or the
    current working directory itself - a typo like `--work-dir ~` shouldn't
    nuke a user's homedir.
    """
    abs_path = os.path.abspath(path)
    forbidden = {
        os.path.abspath(os.sep),
        os.path.abspath(os.path.expanduser("~")),
        os.path.abspath(os.getcwd()),
    }
    if abs_path in forbidden or len(abs_path.rstrip(os.sep)) < 4:
        logger.warning("--clean refused: %s looks unsafe to wipe", abs_path)
        return

    logger.info("Cleaning work dir: %s", abs_path)
    for entry in os.listdir(abs_path):
        target = os.path.join(abs_path, entry)
        if os.path.isdir(target) and not os.path.islink(target):
            shutil.rmtree(target, ignore_errors=True)
        else:
            try:
                os.remove(target)
            except OSError as exc:
                logger.warning("Could not remove %s: %s", target, exc)
