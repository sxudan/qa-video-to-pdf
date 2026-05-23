"""Local OCR engines - turn a frame image into text lines, on-device.

These engines are model-based (deep learning), not Tesseract. EasyOCR is the
default. The :class:`OCREngine` protocol keeps the rest of the pipeline
decoupled from any specific OCR library, so PaddleOCR/docTR/etc. can be
dropped in by implementing the same two methods.
"""

from __future__ import annotations

import os
import statistics
from typing import List, Protocol, runtime_checkable

from .config import OCRConfig
from .logging_utils import get_logger

logger = get_logger(__name__)


@runtime_checkable
class OCREngine(Protocol):
    """Anything that can read text off an image file."""

    def read_lines(self, image_path: str) -> List[str]:
        """Return the text on the image as ordered, top-to-bottom lines."""
        ...

    def read_text(self, image_path: str) -> str:
        """Return the text on the image as a single newline-joined string."""
        ...


class EasyOCREngine:
    """OCR engine backed by EasyOCR (a deep-learning OCR model).

    The underlying Reader is expensive to build (it loads model weights), so
    it is created lazily on first use and then reused for every frame.
    """

    def __init__(self, config: OCRConfig | None = None) -> None:
        self.config = config or OCRConfig()
        self._reader = None  # built lazily by _get_reader()

    def _get_reader(self):
        """Lazily construct and cache the EasyOCR Reader."""
        if self._reader is None:
            import easyocr  # imported here so the heavy dep is optional

            logger.info(
                "Loading EasyOCR model (languages=%s, gpu=%s) - first run "
                "may download weights...",
                self.config.languages, self.config.use_gpu,
            )
            self._reader = easyocr.Reader(
                self.config.languages, gpu=self.config.use_gpu, verbose=False,
            )
        return self._reader

    def read_lines(self, image_path: str) -> List[str]:
        """OCR the image and group word boxes into reading-ordered lines."""
        results = self._get_reader().readtext(image_path, detail=1, paragraph=False)
        boxes = [_Box.from_result(r) for r in results if r[1] and r[1].strip()]
        lines = _group_into_lines(boxes)
        if self.config.dump_text:
            _write_sidecar(image_path, "\n".join(lines))
        return lines

    def read_text(self, image_path: str) -> str:
        text = "\n".join(self.read_lines(image_path))
        return text


def _write_sidecar(image_path: str, text: str) -> None:
    """Write the OCR output to <image>.txt for after-the-fact debugging."""
    sidecar = os.path.splitext(image_path)[0] + ".txt"
    try:
        with open(sidecar, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as exc:
        logger.warning("Could not write OCR sidecar %s: %s", sidecar, exc)


# -- line-grouping helpers -------------------------------------------------

class _Box:
    """A single OCR text box with the geometry we need for ordering."""

    __slots__ = ("text", "x_min", "y_center", "height")

    def __init__(self, text: str, x_min: float, y_center: float, height: float):
        self.text = text
        self.x_min = x_min
        self.y_center = y_center
        self.height = height

    @classmethod
    def from_result(cls, result) -> "_Box":
        bbox, text, _conf = result
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        return cls(
            text=text.strip(),
            x_min=min(xs),
            y_center=sum(ys) / len(ys),
            height=max(ys) - min(ys),
        )


def _group_into_lines(boxes: List[_Box]) -> List[str]:
    """Merge word boxes that share a row into single text lines."""
    if not boxes:
        return []

    median_height = statistics.median(b.height for b in boxes) or 10.0
    row_tolerance = median_height * 0.7

    lines: List[str] = []
    current: List[_Box] = []
    current_y = None

    for box in sorted(boxes, key=lambda b: b.y_center):
        if current_y is None or abs(box.y_center - current_y) <= row_tolerance:
            current.append(box)
            # Track the running mean y so a line can drift slightly.
            current_y = sum(b.y_center for b in current) / len(current)
        else:
            lines.append(_join_row(current))
            current = [box]
            current_y = box.y_center

    if current:
        lines.append(_join_row(current))
    return [ln for ln in lines if ln]


def _join_row(row: List[_Box]) -> str:
    """Join the boxes of one row left-to-right into a single string."""
    return " ".join(b.text for b in sorted(row, key=lambda b: b.x_min)).strip()
