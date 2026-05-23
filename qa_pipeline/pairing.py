"""Stage 3 - merge question screens with their answer screens.

The video plays as: question screen, answer screen, question screen, ... so
the extracted frames arrive in that order. This stage walks the ordered
extractions and assembles one :class:`QAItem` per question.

Design notes:
  * A new question screen *flushes* whatever question was being built.
  * Answer screens are merged into the current question; an explanation that
    spans two screens is therefore concatenated rather than lost.
  * Answer screens often restate the question/options - we backfill those
    only when the question screen didn't already provide them.
"""

from __future__ import annotations

from typing import List, Optional

from .logging_utils import get_logger
from .models import FrameExtraction, QAItem

logger = get_logger(__name__)


class QAPairer:
    """Assembles ordered frame extractions into a list of QAItems."""

    def pair(self, extractions: List[FrameExtraction]) -> List[QAItem]:
        """Return one QAItem per question, numbered in playback order."""
        items: List[QAItem] = []
        pending: Optional[QAItem] = None

        def flush() -> None:
            nonlocal pending
            if pending is not None and (pending.question or pending.answer):
                items.append(pending)
            pending = None

        for ex in extractions:
            if ex.is_question:
                flush()
                pending = QAItem(
                    number=0,
                    question=ex.question,
                    options=list(ex.options),
                )
            elif ex.is_answer:
                if pending is None:
                    # Answer with no preceding question (e.g. video started
                    # mid-stream) - start a question from whatever it shows.
                    pending = QAItem(number=0, question=ex.question,
                                      options=list(ex.options))
                self._merge_answer(pending, ex)
            # "other" frames (titles, blanks) are intentionally ignored.

        flush()

        for i, item in enumerate(items, start=1):
            item.number = i
        logger.info("Paired %d question(s) from %d frame(s)",
                    len(items), len(extractions))
        return items

    @staticmethod
    def _merge_answer(item: QAItem, ex: FrameExtraction) -> None:
        """Fold an answer screen into the question being built."""
        # Backfill question text / options only if still missing.
        if not item.question and ex.question:
            item.question = ex.question
        if not item.options and ex.options:
            item.options = list(ex.options)
        # First answer wins; later answer screens only extend the explanation.
        if not item.answer and ex.answer:
            item.answer = ex.answer
        if ex.explanation and ex.explanation not in item.explanation:
            item.explanation = (
                f"{item.explanation} {ex.explanation}".strip()
                if item.explanation else ex.explanation
            )
