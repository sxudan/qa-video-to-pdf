"""Stage 4 - render the assembled Q&A into a student-friendly PDF.

Layout per question:
  * a coloured "Q1" badge with the question text,
  * the multiple-choice options (the correct one is highlighted),
  * a green "Answer" box,
  * an "Explanation" paragraph.

Uses reportlab's Platypus so questions flow naturally across pages and a
single question is never awkwardly split.
"""

from __future__ import annotations

import html
import re
from typing import List

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .logging_utils import get_logger
from .models import QAItem

logger = get_logger(__name__)

# -- colour palette --------------------------------------------------------
INK = colors.HexColor("#1f2933")
ACCENT = colors.HexColor("#2563eb")        # question badge / headings
CORRECT_BG = colors.HexColor("#dcfce7")    # highlighted correct option
ANSWER_BG = colors.HexColor("#ecfdf5")     # answer box background
ANSWER_BORDER = colors.HexColor("#10b981")
MUTED = colors.HexColor("#52606d")


class PDFRenderer:
    """Renders a list of QAItems into a polished PDF file."""

    def __init__(self, title: str = "Practice Questions") -> None:
        self.title = title
        self._styles = self._build_styles()

    # -- public API ---------------------------------------------------------

    def render(self, items: List[QAItem], output_path: str) -> str:
        """Write `items` to a PDF at `output_path`; return that path."""
        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            topMargin=2.0 * cm,
            bottomMargin=2.0 * cm,
            leftMargin=2.2 * cm,
            rightMargin=2.2 * cm,
            title=self.title,
        )
        story: list = []
        self._add_header(story, len(items))
        for item in items:
            story.append(KeepTogether(self._render_item(item)))
            story.append(Spacer(1, 0.6 * cm))
        doc.build(story)
        logger.info("Wrote PDF with %d question(s) -> %s", len(items), output_path)
        return output_path

    # -- styling ------------------------------------------------------------

    def _build_styles(self) -> dict:
        base = getSampleStyleSheet()
        return {
            "title": ParagraphStyle(
                "QTitle", parent=base["Title"], textColor=ACCENT,
                fontSize=22, spaceAfter=4,
            ),
            "subtitle": ParagraphStyle(
                "QSubtitle", parent=base["Normal"], textColor=MUTED,
                fontSize=10, spaceAfter=2,
            ),
            "question": ParagraphStyle(
                "QQuestion", parent=base["Normal"], textColor=INK,
                fontSize=12, leading=16, fontName="Helvetica-Bold",
                alignment=TA_LEFT,
            ),
            "option": ParagraphStyle(
                "QOption", parent=base["Normal"], textColor=INK,
                fontSize=11, leading=15, leftIndent=10,
            ),
            "label": ParagraphStyle(
                "QLabel", parent=base["Normal"], textColor=ANSWER_BORDER,
                fontSize=10, fontName="Helvetica-Bold", spaceAfter=2,
            ),
            "answer": ParagraphStyle(
                "QAnswer", parent=base["Normal"], textColor=INK,
                fontSize=11, leading=15,
            ),
            "explanation": ParagraphStyle(
                "QExplanation", parent=base["Normal"], textColor=MUTED,
                fontSize=10.5, leading=15,
            ),
        }

    # -- building blocks ----------------------------------------------------

    def _add_header(self, story: list, count: int) -> None:
        story.append(Paragraph(html.escape(self.title), self._styles["title"]))
        story.append(Paragraph(
            f"{count} question{'s' if count != 1 else ''} &middot; "
            "auto-generated from video",
            self._styles["subtitle"],
        ))
        story.append(Spacer(1, 0.7 * cm))

    def _render_item(self, item: QAItem) -> list:
        """Return the flowables for a single question block."""
        flow: list = [self._question_row(item)]
        flow.append(Spacer(1, 0.2 * cm))

        for option in item.options:
            flow.append(self._option_row(option, item.answer))

        if item.answer or item.explanation:
            flow.append(Spacer(1, 0.25 * cm))
            flow.append(self._answer_box(item))
        return flow

    def _question_row(self, item: QAItem) -> Table:
        """A coloured number badge next to the question text."""
        badge = Paragraph(
            f"<font color='white'><b>Q{item.number}</b></font>",
            ParagraphStyle("badge", fontSize=12, leading=16, alignment=1),
        )
        question = Paragraph(
            html.escape(item.question or "(question text unavailable)"),
            self._styles["question"],
        )
        table = Table([[badge, question]], colWidths=[1.4 * cm, None])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), ACCENT),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (1, 0), (1, 0), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("ROUNDEDCORNERS", [4, 4, 4, 4]),
        ]))
        return table

    def _option_row(self, option: str, answer: str) -> Table:
        """One option line, shaded green if it is the correct answer."""
        correct = self._is_correct(option, answer)
        marker = "&#10003; " if correct else ""
        para = Paragraph(
            f"{marker}{html.escape(option)}", self._styles["option"]
        )
        table = Table([[para]], colWidths=[None])
        style = [
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        if correct:
            style.append(("BACKGROUND", (0, 0), (-1, -1), CORRECT_BG))
        table.setStyle(TableStyle(style))
        return table

    def _answer_box(self, item: QAItem) -> Table:
        """A bordered, light-green box holding the answer + explanation."""
        inner: list = []
        if item.answer:
            inner.append(Paragraph("ANSWER", self._styles["label"]))
            inner.append(Paragraph(html.escape(item.answer),
                                   self._styles["answer"]))
        if item.explanation:
            if inner:
                inner.append(Spacer(1, 0.2 * cm))
            inner.append(Paragraph("EXPLANATION", self._styles["label"]))
            inner.append(Paragraph(html.escape(item.explanation),
                                   self._styles["explanation"]))

        box = Table([[inner]], colWidths=[None])
        box.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), ANSWER_BG),
            ("BOX", (0, 0), (-1, -1), 1, ANSWER_BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ]))
        return box

    @staticmethod
    def _is_correct(option: str, answer: str) -> bool:
        """Best-effort check that `option` is the stated correct `answer`.

        Strategy, in order of reliability:
          1. If both strings start with an option letter (A/B/C/D), compare
             those letters directly. This is by far the most reliable signal
             and tolerates OCR variation in the wording.
          2. If the answer is just a bare letter (e.g. "B" or "(B)"), match it
             against the option's leading letter.
          3. Otherwise, fall back to token-overlap similarity on the bodies
             (after stripping the leading letter). Requires substantial
             overlap, so short generic answers like "use" or "." don't tick
             every option.
        """
        if not answer or not option:
            return False

        opt_letter = _leading_letter(option)
        ans_letter = _leading_letter(answer)

        if opt_letter and ans_letter:
            return opt_letter == ans_letter

        bare = answer.strip().strip("()").rstrip(").").strip()
        if opt_letter and len(bare) == 1 and bare.isalpha():
            return bare.upper() == opt_letter

        opt_tokens = _word_tokens(_strip_leading_letter(option))
        ans_tokens = _word_tokens(_strip_leading_letter(answer))
        if not opt_tokens or not ans_tokens:
            return False
        overlap = len(opt_tokens & ans_tokens) / len(opt_tokens | ans_tokens)
        return overlap >= 0.6


_LEADING_LETTER_RE = re.compile(r"^\s*\(?\s*([A-Da-d])\s*[\.\)\:]")


def _leading_letter(text: str) -> str | None:
    """Return the option letter ('A'..'D') at the start of `text`, if any."""
    match = _LEADING_LETTER_RE.match(text)
    return match.group(1).upper() if match else None


def _strip_leading_letter(text: str) -> str:
    """Drop a leading option-letter prefix like 'A. ' or '(B) '."""
    return _LEADING_LETTER_RE.sub("", text, count=1).strip()


def _word_tokens(text: str) -> set[str]:
    """Lowercased word tokens, ignoring punctuation and short noise words."""
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}
