"""qa_pipeline - turn a text-only quiz video into a student-friendly PDF.

The pipeline is split into small, single-responsibility modules so each stage
can be tested, swapped, or reused independently:

    frames      -> extract one clean frame per on-screen "slide"
    extractors  -> read the text off each frame (pluggable; OpenAI VLM by default)
    pairing     -> merge question slides with their answer slides
    pdf_renderer-> render the final PDF
    pipeline    -> orchestrates the four stages above
"""

from .config import Config
from .models import Frame, FrameExtraction, QAItem
from .pipeline import QAVideoPipeline

__all__ = [
    "Config",
    "Frame",
    "FrameExtraction",
    "QAItem",
    "QAVideoPipeline",
]

__version__ = "1.0.0"
