"""Text extractors - read the Q&A content from each extracted frame.

`BaseExtractor` defines the contract. Three interchangeable backends ship:

  * OCROpenAIExtractor  - local OCR for text, OpenAI structures it  (default)
  * OCROfflineExtractor - local OCR + heuristic parser, no API, no cost
  * OpenAIVLMExtractor  - sends the image to an OpenAI vision model

`build_extractor(config)` picks the right one for `config.backend`. Adding a
new backend only means implementing `BaseExtractor` and adding it to the
factory - no other stage changes.
"""

from .base import BaseExtractor
from .factory import build_extractor
from .ocr_offline import OCROfflineExtractor
from .ocr_openai import OCROpenAIExtractor
from .openai_vlm import OpenAIVLMExtractor

__all__ = [
    "BaseExtractor",
    "build_extractor",
    "OCROpenAIExtractor",
    "OCROfflineExtractor",
    "OpenAIVLMExtractor",
]
