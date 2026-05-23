"""Prompt text for the OpenAI-backed extractors.

Kept in its own module so prompts can be reviewed and tweaked without
touching API-call logic.

  * TEXT_*  - used by the default backend: only raw OCR text is sent.
  * VISION_* - used by the optional VLM backend: the image is sent.
"""

# The JSON shape both backends must return.
_JSON_SPEC = (
    "Return a JSON object with these fields:\n"
    '  "kind": one of "question", "answer", "other"\n'
    '         - "question": shows a question and its multiple-choice options\n'
    '         - "answer":   shows the correct answer and/or an explanation\n'
    '         - "other":    a title, intro, or blank/transition screen\n'
    '  "question": the full question text, or "" if not present\n'
    '  "options": array of option strings, e.g. ["A. Paris", "B. Rome"]; [] if none\n'
    '  "answer": the stated correct answer, or "" if not present\n'
    '  "explanation": the explanation text, or "" if not present\n'
    '  "raw_text": the cleaned text you based this on\n'
    "Return only the JSON object, with no extra commentary."
)

# -- default backend: structure raw OCR text -------------------------------

TEXT_SYSTEM_PROMPT = (
    "You organise text that was extracted by OCR from a single frame of a "
    "quiz video. The frame shows either a QUESTION screen (a question plus "
    "multiple-choice options) or an ANSWER screen (the correct answer plus an "
    "explanation). OCR can introduce small errors (wrong characters, split or "
    "merged words); you may lightly fix obvious OCR mistakes, but never "
    "invent, summarise, or change the actual content. Reply with JSON only."
)

TEXT_USER_PROMPT_TEMPLATE = (
    "Here is the raw OCR text from one frame:\n"
    "-----\n"
    "{ocr_text}\n"
    "-----\n"
    + _JSON_SPEC
)

# -- optional backend: read the image directly -----------------------------

VISION_SYSTEM_PROMPT = (
    "You are an OCR and document-understanding assistant. You are shown a "
    "single still frame from a quiz video showing either a question screen "
    "or an answer/explanation screen. Read every word exactly as it appears. "
    "Do not invent, summarise, or correct content. Reply with JSON only."
)

VISION_USER_PROMPT = "Analyse this frame. " + _JSON_SPEC


# -- bulk variant: structure many OCR'd frames in a single call ------------

BULK_TEXT_SYSTEM_PROMPT = (
    "You organise OCR'd text from a sequence of quiz-video frames. For EACH "
    "frame you are given, decide whether it is a QUESTION screen "
    "(question + options), an ANSWER screen (correct answer + explanation), "
    "or OTHER (title, intro, transition, blank). OCR can introduce small "
    "errors; you may lightly fix obvious OCR mistakes, but never invent, "
    "summarise, or change the actual content. Treat each frame independently "
    "- do not mix content between frames. Reply with JSON only."
)

BULK_TEXT_USER_PROMPT_HEADER = (
    "Below are {n} frames, each delimited by `===== FRAME <index> =====`. "
    "Return a single JSON object of the form:\n"
    '  {{ "frames": [ {{ "index": 0, "kind": "...", "question": "...", '
    '"options": [...], "answer": "...", "explanation": "...", '
    '"raw_text": "..." }}, ... ] }}\n'
    "The `frames` array MUST contain exactly one entry per input frame, in "
    "the same order, with the matching integer `index`. Each entry uses the "
    "same field meanings as a single-frame reply:\n"
    '  "kind": one of "question", "answer", "other"\n'
    '  "question": the full question text, or "" if not present\n'
    '  "options": array of option strings, e.g. ["A. Paris", "B. Rome"]; '
    "[] if none\n"
    '  "answer": the stated correct answer, or "" if not present\n'
    '  "explanation": the explanation text, or "" if not present\n'
    '  "raw_text": the cleaned text you based this on\n'
    "Return only the JSON object, with no extra commentary.\n\n"
)
