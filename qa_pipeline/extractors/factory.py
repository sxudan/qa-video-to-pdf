"""Extractor factory - build the right extractor for the chosen backend.

Centralising this keeps the pipeline free of backend-specific wiring; adding
a new backend means adding one branch here.
"""

from __future__ import annotations

from ..config import (
    BACKEND_OCR_OFFLINE,
    BACKEND_OCR_OPENAI,
    BACKEND_VLM,
    Config,
)
from ..ocr_engines import EasyOCREngine
from .base import BaseExtractor
from .ocr_offline import OCROfflineExtractor
from .ocr_openai import OCROpenAIExtractor
from .openai_vlm import OpenAIVLMExtractor


def build_extractor(config: Config) -> BaseExtractor:
    """Return the extractor implementation for ``config.backend``."""
    if config.backend == BACKEND_OCR_OPENAI:
        return OCROpenAIExtractor(
            EasyOCREngine(config.ocr),
            config.openai,
            bulk=config.bulk,
            bulk_batch_size=config.bulk_batch_size,
        )
    if config.backend == BACKEND_OCR_OFFLINE:
        return OCROfflineExtractor(EasyOCREngine(config.ocr), config.ocr)
    if config.backend == BACKEND_VLM:
        return OpenAIVLMExtractor(config.openai)
    raise ValueError(f"Unknown backend: {config.backend!r}")
