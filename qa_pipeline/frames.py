"""Stage 1 - extract one clean frame per on-screen "slide".

A text-only quiz video is a sequence of static screens (question screen,
answer screen, ...) separated by short transitions. Instead of OCR-ing every
frame, we detect when the screen *changes* and keep a single representative
frame from the middle of each stable screen.

Algorithm (single pass over the video):

  1. Sample the video at `sample_fps` frames per second (we don't need them all).
  2. For each sample, cheaply compare a small grayscale copy against the
     *anchor* (the first frame of the current screen). Comparing against the
     anchor - rather than the previous sample - means slow fades are still
     detected once they have drifted far enough.
  3. When the difference crosses `diff_threshold`, the current screen ends and
     a new one begins.
  4. A screen is kept only if it lasted at least `min_segment_seconds`; this
     discards fades and other brief transition artefacts.
  5. The middle frame of each kept screen is written to disk - the middle is
     safely past any fade-in and before any fade-out.
"""

from __future__ import annotations

import os
from typing import List

import cv2
import numpy as np

from .config import FrameConfig
from .logging_utils import get_logger
from .models import Frame

logger = get_logger(__name__)


class FrameExtractionError(RuntimeError):
    """Raised when the video cannot be opened or contains no usable frames."""


class FrameExtractor:
    """Extracts unique, clean frames from a text-slideshow style video."""

    def __init__(self, config: FrameConfig | None = None) -> None:
        self.config = config or FrameConfig()

    # -- public API ---------------------------------------------------------

    def extract(self, video_path: str, output_dir: str) -> List[Frame]:
        """Extract unique frames from `video_path` into `output_dir`.

        Returns the saved frames in chronological order.
        """
        if not os.path.isfile(video_path):
            raise FrameExtractionError(f"Video not found: {video_path}")
        os.makedirs(output_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FrameExtractionError(f"Could not open video: {video_path}")

        try:
            return self._scan(cap, output_dir)
        finally:
            cap.release()

    # -- internals ----------------------------------------------------------

    def _scan(self, cap: "cv2.VideoCapture", output_dir: str) -> List[Frame]:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        sample_step = max(1, int(round(fps / self.config.sample_fps)))
        logger.info("Video fps=%.2f, sampling every %d frame(s)", fps, sample_step)

        saved: List[Frame] = []
        # Buffer holding every sampled full frame of the *current* screen.
        segment_full: List[np.ndarray] = []
        segment_start_ts: float = 0.0
        segment_end_ts: float = 0.0
        anchor_small: np.ndarray | None = None

        frame_no = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if frame_no % sample_step != 0:
                continue

            timestamp = frame_no / fps
            small = self._small_gray(frame)

            if anchor_small is None:
                # First sample: open the first screen.
                anchor_small = small
                segment_full = [frame]
                segment_start_ts = segment_end_ts = timestamp
                continue

            if self._mean_diff(small, anchor_small) > self.config.diff_threshold:
                # Screen changed -> finalise the previous one, then start fresh.
                self._maybe_save(
                    segment_full, segment_start_ts, segment_end_ts,
                    output_dir, saved,
                )
                anchor_small = small
                segment_full = [frame]
                segment_start_ts = segment_end_ts = timestamp
            else:
                # Same screen still showing.
                segment_full.append(frame)
                segment_end_ts = timestamp

        # Flush the final screen.
        self._maybe_save(
            segment_full, segment_start_ts, segment_end_ts, output_dir, saved,
        )

        if not saved:
            raise FrameExtractionError(
                "No stable screens found. Try lowering min_segment_seconds "
                "or diff_threshold."
            )
        logger.info("Extracted %d unique frame(s)", len(saved))
        return saved

    def _maybe_save(
        self,
        segment_full: List[np.ndarray],
        start_ts: float,
        end_ts: float,
        output_dir: str,
        saved: List[Frame],
    ) -> None:
        """Persist the middle frame of a screen if it lasted long enough."""
        if not segment_full:
            return
        duration = end_ts - start_ts
        if duration < self.config.min_segment_seconds:
            logger.debug("Skipping short screen (%.2fs) at %.2fs", duration, start_ts)
            return

        mid = segment_full[len(segment_full) // 2]
        index = len(saved)
        path = os.path.join(output_dir, f"frame_{index:03d}.png")
        cv2.imwrite(path, mid)
        midpoint_ts = start_ts + duration / 2.0
        saved.append(Frame(index=index, timestamp=round(midpoint_ts, 2), path=path))
        logger.debug("Saved screen %d (%.2fs long) -> %s", index, duration, path)

    def _small_gray(self, frame: np.ndarray) -> np.ndarray:
        """Downscale + grayscale a frame for cheap, robust comparison."""
        h, w = frame.shape[:2]
        target_w = self.config.resize_width
        target_h = max(1, int(h * target_w / w))
        small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def _mean_diff(a: np.ndarray, b: np.ndarray) -> float:
        """Mean absolute pixel difference between two equal-sized images."""
        return float(np.mean(cv2.absdiff(a, b)))
