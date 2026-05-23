"""Optional extractor - OpenAI vision-language model.

This sends the *image* to OpenAI, which is the most accurate option (it can
even read a colour-highlighted correct answer) but also the most expensive.
The default backend (``ocr-openai``) sends only OCR text and is much cheaper.
Kept here because the pluggable design makes it essentially free to provide.
"""

from __future__ import annotations

import base64
import mimetypes

from ..config import OpenAIConfig
from ..models import Frame, FrameExtraction
from .base import BaseExtractor
from .openai_client import build_client
from .prompts import VISION_SYSTEM_PROMPT, VISION_USER_PROMPT
from .response_parsing import parse_qa_json


class OpenAIVLMExtractor(BaseExtractor):
    """Extracts Q&A content from frames using an OpenAI vision model."""

    def __init__(self, config: OpenAIConfig) -> None:
        super().__init__(max_workers=config.max_workers)
        self.config = config
        self._client = build_client(config)

    def extract_frame(self, frame: Frame) -> FrameExtraction:
        """Send one frame image to the VLM and parse its JSON response."""
        data_url = self._encode_image(frame.path)
        response = self._client.chat.completions.create(
            model=self.config.model,
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": VISION_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_USER_PROMPT},
                        {"type": "image_url",
                         "image_url": {"url": data_url, "detail": "high"}},
                    ],
                },
            ],
        )
        content = response.choices[0].message.content or "{}"
        return parse_qa_json(frame, content)

    @staticmethod
    def _encode_image(path: str) -> str:
        """Read an image file and return a base64 data URL."""
        mime = mimetypes.guess_type(path)[0] or "image/png"
        with open(path, "rb") as fh:
            encoded = base64.b64encode(fh.read()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
