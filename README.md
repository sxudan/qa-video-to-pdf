# Quiz Video → PDF

Turns a text-only quiz video (a question screen, then an answer/explanation
screen, repeating) into a clean, student-friendly PDF.

## How it works

The pipeline has four small, independent stages:

| Stage | Module | What it does |
|-------|--------|--------------|
| 1. Frames | `frames.py` | Detects when the screen changes and saves one clean frame per slide (skips transitions). |
| 2. Extract | `extractors/` | Reads the Q&A text off each frame. Pluggable backend. |
| 3. Pair | `pairing.py` | Merges each question screen with its answer screen. |
| 4. Render | `pdf_renderer.py` | Lays the result out as a polished PDF. |

`pipeline.py` wires them together.

## Extraction backends

The extractor is pluggable — pick one with `--backend`:

| Backend | How it extracts | Cost | Notes |
|---------|-----------------|------|-------|
| `ocr-openai` *(default)* | Local OCR reads the text on-device, then **only the raw text** is sent to OpenAI to structure it. | Cheap (text tokens only) | Needs `OPENAI_API_KEY`. |
| `ocr-offline` | Local OCR + a rule-based heuristic parser. | Free | No API key. Works best when the video uses explicit "Answer:" / "Explanation:" labels. |
| `vlm` | Sends the frame *image* to an OpenAI vision model. | Most expensive | Most accurate; can read colour-highlighted answers. |

OCR is done locally with **EasyOCR** (a deep-learning OCR model, not Tesseract).

## Setup

```bash
./setup.sh                       # creates .venv and installs dependencies
cp .env.example .env             # then add your OPENAI_API_KEY
source .venv/bin/activate
```

The first OCR run downloads the EasyOCR model weights (one-time).

## Usage

```bash
# default backend (local OCR + OpenAI text structuring)
python main.py quiz.mp4

# fully offline — no API key, no cost
python main.py quiz.mp4 --backend ocr-offline

# custom title + also export structured JSON
python main.py quiz.mp4 -o study_guide.pdf --title "Biology Unit 3" --json out.json
```

Useful flags: `--backend`, `--lang en hi`, `--gpu`, `--model`, `--keep-frames`,
`--sample-fps`, `--diff-threshold`, `--min-segment`, `-v`. Run
`python main.py -h` for the full list.

## Use it as a library

```python
from qa_pipeline import Config, QAVideoPipeline

config = Config.from_env()
config.backend = "ocr-offline"          # or "ocr-openai" / "vlm"
result = QAVideoPipeline(config).run("quiz.mp4", "quiz.pdf", json_path="quiz.json")

print(len(result.items), "questions")   # result.items is a list of QAItem
```

## Adding a new backend

Implement `extract_frame` on a `BaseExtractor` subclass and add one branch to
`extractors/factory.py`. Nothing else in the pipeline changes.

## Project layout

```
qa_video_to_pdf/
├── main.py                     CLI entry point
├── setup.sh                    creates the venv + installs deps
├── requirements.txt
├── .env.example
└── qa_pipeline/
    ├── config.py               all tunable settings
    ├── models.py               Frame / FrameExtraction / QAItem dataclasses
    ├── frames.py               stage 1 — frame extraction
    ├── ocr_engines.py          local OCR (EasyOCR) + line grouping
    ├── qa_text_parser.py       heuristic text → structure parser
    ├── pairing.py              stage 3 — question/answer pairing
    ├── pdf_renderer.py         stage 4 — PDF layout
    ├── pipeline.py             orchestrates all four stages
    └── extractors/             stage 2 — pluggable text extractors
        ├── base.py             BaseExtractor interface
        ├── factory.py          backend selection
        ├── ocr_openai.py       local OCR + OpenAI text structuring
        ├── ocr_offline.py      local OCR + heuristic parser
        └── openai_vlm.py       OpenAI vision backend
```

## Limitations

- The video is assumed to alternate question screen → answer screen.
- `ocr-offline` relies on visible "Answer:" / "Explanation:" text; if the video
  only marks the answer by colour-highlighting an option, use `vlm`.
- OCR accuracy depends on video resolution; 720p or higher works best.
