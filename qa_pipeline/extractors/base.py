"""Abstract base class for frame-text extractors.

The pipeline depends only on this interface, so the VLM backend can be
swapped for a local OCR model without touching any other stage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import List

from ..logging_utils import get_logger
from ..models import Frame, FrameExtraction

logger = get_logger(__name__)


class BaseExtractor(ABC):
    """Reads structured Q&A text from frames.

    Subclasses implement :meth:`extract_frame` for a single frame.
    :meth:`extract_all` is provided for free and runs frames concurrently
    while preserving their original order.
    """

    def __init__(self, max_workers: int = 4) -> None:
        self.max_workers = max(1, max_workers)

    @abstractmethod
    def extract_frame(self, frame: Frame) -> FrameExtraction:
        """Extract the Q&A text content from a single frame."""
        raise NotImplementedError

    def extract_all(self, frames: List[Frame]) -> List[FrameExtraction]:
        """Extract every frame, concurrently, returning results in order."""
        if not frames:
            return []
        logger.info(
            "Extracting text from %d frame(s) with %d worker(s)",
            len(frames), self.max_workers,
        )
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            # executor.map preserves input ordering of the results.
            results = list(pool.map(self._safe_extract, frames))
        return results

    def _safe_extract(self, frame: Frame) -> FrameExtraction:
        """Wrap :meth:`extract_frame` so one bad frame can't abort the run."""
        try:
            return self.extract_frame(frame)
        except Exception as exc:  # noqa: BLE001 - deliberately broad
            logger.warning("Frame %d failed to extract: %s", frame.index, exc)
            return FrameExtraction(frame=frame, kind="other")
