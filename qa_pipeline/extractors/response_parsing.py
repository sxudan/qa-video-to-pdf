"""Shared helper - turn an OpenAI JSON reply into a FrameExtraction.

Both OpenAI-backed extractors (text and vision) ask the model for the same
JSON shape, so the validation logic lives here in one place.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..logging_utils import get_logger
from ..models import Frame, FrameExtraction

logger = get_logger(__name__)

_VALID_KINDS = {"question", "answer", "other"}


def parse_qa_json(frame: Frame, content: str) -> FrameExtraction:
    """Validate the model's JSON string into a FrameExtraction.

    Falls back to a harmless "other" extraction if the reply is not valid
    JSON, so a single bad response never aborts the whole run.
    """
    try:
        data: Dict[str, Any] = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Frame %d: model returned non-JSON output", frame.index)
        return FrameExtraction(frame=frame, kind="other", raw_text=content or "")

    kind = str(data.get("kind", "other")).strip().lower()
    if kind not in _VALID_KINDS:
        kind = "other"

    options = data.get("options") or []
    if not isinstance(options, list):
        options = []

    return FrameExtraction(
        frame=frame,
        kind=kind,
        question=_clean(data.get("question")),
        options=[_clean(o) for o in options if _clean(o)],
        answer=_clean(data.get("answer")),
        explanation=_clean(data.get("explanation")),
        raw_text=_clean(data.get("raw_text")),
    )


def parse_bulk_qa_json(
    frames: List[Frame], content: str
) -> Optional[List[FrameExtraction]]:
    """Parse a bulk reply ``{"frames": [...]}`` into one extraction per frame.

    Returns ``None`` if the reply is unusable (bad JSON, wrong shape, or
    wrong length). Callers should fall back to per-frame extraction in
    that case rather than silently dropping data.
    """
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Bulk reply was not valid JSON; falling back to per-frame.")
        return None

    entries = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(entries, list) or len(entries) != len(frames):
        logger.warning(
            "Bulk reply had %s entries, expected %d; falling back to per-frame.",
            len(entries) if isinstance(entries, list) else "n/a", len(frames),
        )
        return None

    # Build by-index lookup so out-of-order replies still align correctly.
    by_index: Dict[int, Dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        try:
            by_index[int(entry.get("index"))] = entry
        except (TypeError, ValueError):
            continue

    results: List[FrameExtraction] = []
    for i, frame in enumerate(frames):
        entry = by_index.get(i)
        if entry is None:
            logger.warning("Bulk reply missing entry for frame %d", i)
            return None
        results.append(_entry_to_extraction(frame, entry))
    return results


def _entry_to_extraction(frame: Frame, data: Dict[str, Any]) -> FrameExtraction:
    """Same validation as parse_qa_json, but for one entry of a bulk reply."""
    kind = str(data.get("kind", "other")).strip().lower()
    if kind not in _VALID_KINDS:
        kind = "other"
    options = data.get("options") or []
    if not isinstance(options, list):
        options = []
    return FrameExtraction(
        frame=frame,
        kind=kind,
        question=_clean(data.get("question")),
        options=[_clean(o) for o in options if _clean(o)],
        answer=_clean(data.get("answer")),
        explanation=_clean(data.get("explanation")),
        raw_text=_clean(data.get("raw_text")),
    )


def _clean(value: Any) -> str:
    """Coerce a value to a stripped string ('' for None)."""
    if value is None:
        return ""
    return str(value).strip()
