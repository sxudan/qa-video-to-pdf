#!/usr/bin/env python3
"""Command-line entry point for the quiz-video -> PDF pipeline.

Examples
--------
  # default: local OCR for text, OpenAI structures it (cheap)
  python main.py quiz.mp4

  # fully offline - no API key, no cost
  python main.py quiz.mp4 --backend ocr-offline

  python main.py quiz.mp4 -o study_guide.pdf --title "Biology Unit 3"
  python main.py quiz.mp4 --json questions.json --keep-frames -v

Set OPENAI_API_KEY in a `.env` file (see .env.example) or in your shell.
The key is only needed for the `ocr-openai` (default) and `vlm` backends.
"""

from __future__ import annotations

import argparse
import os
import sys

from qa_pipeline import Config, QAVideoPipeline
from qa_pipeline.config import VALID_BACKENDS
from qa_pipeline.logging_utils import configure_logging, get_logger

logger = get_logger("main")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qa-video-to-pdf",
        description="Turn a text-only quiz video into a student-friendly PDF.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("video", help="path to the input quiz video")
    parser.add_argument("-o", "--output", default=None,
                        help="output PDF path (default: <video name>.pdf)")
    parser.add_argument("--title", default="Practice Questions",
                        help="heading shown at the top of the PDF")
    parser.add_argument("--backend", choices=VALID_BACKENDS, default=None,
                        help="extraction backend (default: ocr-openai)")
    parser.add_argument("--json", dest="json_path", default=None,
                        help="also write the structured Q&A to this JSON file")
    parser.add_argument("--work-dir", default=None,
                        help="directory for intermediate frames "
                             "(default: a temp dir)")
    parser.add_argument("--keep-frames", action="store_true",
                        help="keep the extracted frame images for inspection")
    parser.add_argument("--clean", action="store_true",
                        help="wipe --work-dir before extraction so stale "
                             "frames/sidecars from a previous run can't "
                             "contaminate debugging")
    # OCR options.
    parser.add_argument("--lang", nargs="+", default=None, metavar="CODE",
                        help="OCR language code(s), e.g. --lang en hi")
    parser.add_argument("--gpu", action="store_true",
                        help="use the GPU for OCR (needs a CUDA build of torch)")
    # OpenAI options.
    parser.add_argument("--model", default=None,
                        help="OpenAI model (overrides OPENAI_MODEL)")
    # Frame-extraction tuning.
    parser.add_argument("--sample-fps", type=float, default=None,
                        help="frames per second to inspect")
    parser.add_argument("--diff-threshold", type=float, default=None,
                        help="screen-change sensitivity (lower = more frames)")
    parser.add_argument("--min-segment", type=float, default=None,
                        help="ignore screens shorter than this many seconds")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="enable debug logging")
    parser.add_argument("--no-bulk", action="store_true",
                        help="ocr-openai: send one API call per frame instead "
                             "of batching frames into bulk calls")
    parser.add_argument("--bulk-batch-size", type=int, default=None,
                        help="ocr-openai bulk mode: max frames per API call "
                             "(default: 20). Lower if you hit timeouts.")
    parser.add_argument("--log-file", default=None, metavar="PATH",
                        help="also write full debug logs to this file")
    return parser


def build_config(args: argparse.Namespace) -> Config:
    """Build a Config from environment defaults plus CLI overrides."""
    config = Config.from_env()
    config.verbose = args.verbose
    if args.backend:
        config.backend = args.backend
    if args.model:
        config.openai.model = args.model
    if args.lang:
        config.ocr.languages = args.lang
    if args.gpu:
        config.ocr.use_gpu = True
    if args.sample_fps is not None:
        config.frames.sample_fps = args.sample_fps
    if args.diff_threshold is not None:
        config.frames.diff_threshold = args.diff_threshold
    if args.min_segment is not None:
        config.frames.min_segment_seconds = args.min_segment
    # When the user keeps frames they're debugging — dump the raw OCR text
    # alongside each image so misreads can be inspected directly.
    if args.keep_frames:
        config.ocr.dump_text = True
    if args.no_bulk:
        config.bulk = False
    if args.bulk_batch_size is not None:
        config.bulk_batch_size = args.bulk_batch_size
    return config


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(verbose=args.verbose, log_file=args.log_file)

    if not os.path.isfile(args.video):
        logger.error("Input video not found: %s", args.video)
        return 2

    output_pdf = args.output or f"{os.path.splitext(args.video)[0]}.pdf"
    config = build_config(args)

    try:
        config.validate()
    except (RuntimeError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    if args.clean and not args.work_dir:
        logger.error("--clean requires --work-dir (won't touch a temp dir)")
        return 2

    try:
        pipeline = QAVideoPipeline(config)
        result = pipeline.run(
            video_path=args.video,
            output_pdf=output_pdf,
            title=args.title,
            work_dir=args.work_dir,
            keep_frames=args.keep_frames,
            json_path=args.json_path,
            clean_work_dir=args.clean,
        )
    except Exception as exc:  # noqa: BLE001 - top-level guard for a clean exit
        logger.error("Pipeline failed: %s", exc)
        if args.verbose:
            raise
        return 1

    print()
    print(f"  Backend             : {config.backend}")
    print(f"  Questions extracted : {len(result.items)}")
    print(f"  PDF                 : {result.pdf_path}")
    if result.json_path:
        print(f"  JSON                : {result.json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
