"""Heuristic parser - turn raw OCR text lines into structured Q&A fields.

A local OCR engine only returns *text*; it does not understand layout. This
module applies simple, well-tested rules to decide whether a frame is a
question or an answer screen and to split it into question / options /
answer / explanation.

It is a pure function with no I/O, which makes it trivial to unit-test.
"""

from __future__ import annotations

import re
from typing import Dict, List

# A line such as "A. Paris", "B) Rome", "(C) Berlin", "3. ...".
_OPTION_RE = re.compile(r"^\(?\s*([A-Da-d1-9])\s*[\.\)\:]\s*(.+\S)\s*$")

# Keyword that marks an answer line, e.g. "Answer: B", "Correct answer - Rome".
_ANSWER_RE = re.compile(r"(?i)\b(correct\s+answer|answer|ans)\b\s*[:\-\.–]?\s*")

# Keyword that marks the explanation section.
_EXPLANATION_RE = re.compile(r"(?i)\b(explanation|rationale|reason|why)\b\s*[:\-\.–]?\s*")


def parse_frame_text(lines: List[str]) -> Dict[str, object]:
    """Parse ordered OCR text lines into a structured dict.

    Returns keys: kind, question, options, answer, explanation, raw_text.
    `kind` is one of "question", "answer", "other".
    """
    clean = [ln.strip() for ln in lines if ln and ln.strip()]
    raw_text = "\n".join(clean)
    if not clean:
        return _empty(raw_text)

    option_indices = [i for i, ln in enumerate(clean) if _OPTION_RE.match(ln)]
    answer_idx = _first_match(clean, _ANSWER_RE)
    explanation_idx = _first_match(clean, _EXPLANATION_RE)
    has_answer_section = answer_idx is not None or explanation_idx is not None

    # -- classify the frame ------------------------------------------------
    if has_answer_section:
        kind = "answer"
    elif option_indices:
        kind = "question"
    elif any("?" in ln for ln in clean):
        kind = "question"
    else:
        kind = "other"

    # -- question text: everything before options / answer / explanation --
    boundaries = [idx for idx in (
        option_indices[0] if option_indices else None,
        answer_idx,
        explanation_idx,
    ) if idx is not None]
    boundary = min(boundaries) if boundaries else len(clean)
    question = " ".join(clean[:boundary]).strip()

    # -- options -----------------------------------------------------------
    options = [_normalise_option(clean[i]) for i in option_indices]

    # -- answer ------------------------------------------------------------
    answer = ""
    if answer_idx is not None:
        answer = _ANSWER_RE.sub("", clean[answer_idx], count=1).strip()
        if not answer and answer_idx + 1 < len(clean):
            answer = clean[answer_idx + 1].strip()

    # -- explanation -------------------------------------------------------
    explanation = ""
    if explanation_idx is not None:
        head = _EXPLANATION_RE.sub("", clean[explanation_idx], count=1).strip()
        tail = clean[explanation_idx + 1:]
        explanation = " ".join([p for p in [head, *tail] if p]).strip()
    elif answer_idx is not None:
        # No explicit "Explanation:" label - treat any non-option lines that
        # follow the answer line as the explanation.
        tail = [clean[i] for i in range(answer_idx + 1, len(clean))
                if i not in option_indices]
        explanation = " ".join(tail).strip()

    return {
        "kind": kind,
        "question": question,
        "options": options,
        "answer": answer,
        "explanation": explanation,
        "raw_text": raw_text,
    }


# -- helpers ---------------------------------------------------------------

def _first_match(lines: List[str], pattern: re.Pattern) -> int | None:
    for i, ln in enumerate(lines):
        if pattern.search(ln):
            return i
    return None


def _normalise_option(line: str) -> str:
    """Return an option line as a tidy 'A. text' string."""
    match = _OPTION_RE.match(line)
    if not match:
        return line.strip()
    label, text = match.group(1).upper(), match.group(2).strip()
    return f"{label}. {text}"


def _empty(raw_text: str) -> Dict[str, object]:
    return {
        "kind": "other",
        "question": "",
        "options": [],
        "answer": "",
        "explanation": "",
        "raw_text": raw_text,
    }
