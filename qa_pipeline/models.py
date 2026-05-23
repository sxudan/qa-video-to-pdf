"""Plain data containers shared across the pipeline.

Keeping these as small, typed dataclasses (instead of loose dicts) makes the
data flow between stages explicit and easy to test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class Frame:
    """A single clean frame extracted from the video."""

    index: int           # 0-based position in the sequence of unique frames
    timestamp: float     # seconds into the video
    path: str            # absolute path to the saved image file


@dataclass
class FrameExtraction:
    """Text content read off one frame by an extractor.

    `kind` tells the pairing stage whether the frame shows a question
    ("question"), an answer/explanation ("answer"), or neither ("other").
    """

    frame: Frame
    kind: str = "other"                       # "question" | "answer" | "other"
    question: str = ""
    options: List[str] = field(default_factory=list)
    answer: str = ""
    explanation: str = ""
    raw_text: str = ""                        # full text as seen, for debugging

    @property
    def is_question(self) -> bool:
        return self.kind == "question"

    @property
    def is_answer(self) -> bool:
        return self.kind == "answer"


@dataclass
class QAItem:
    """A fully assembled question, ready to render into the PDF."""

    number: int
    question: str
    options: List[str] = field(default_factory=list)
    answer: str = ""
    explanation: str = ""

    def to_dict(self) -> dict:
        """Serialisable form (used when exporting the intermediate JSON)."""
        return {
            "number": self.number,
            "question": self.question,
            "options": self.options,
            "answer": self.answer,
            "explanation": self.explanation,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "QAItem":
        return cls(
            number=int(data.get("number", 0)),
            question=str(data.get("question", "")),
            options=list(data.get("options", []) or []),
            answer=str(data.get("answer", "")),
            explanation=str(data.get("explanation", "")),
        )
