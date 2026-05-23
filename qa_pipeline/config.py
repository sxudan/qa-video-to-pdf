"""Central configuration object.

All tunable knobs live here so the rest of the code never reads os.environ
or hard-codes magic numbers. Build one with `Config.from_env()` and override
fields from CLI arguments as needed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

# Supported extraction backends.
BACKEND_OCR_OPENAI = "ocr-openai"    # local OCR -> raw text -> OpenAI structures it
BACKEND_OCR_OFFLINE = "ocr-offline"  # local OCR -> heuristic parser (no API, free)
BACKEND_VLM = "vlm"                  # send the image to an OpenAI vision model
VALID_BACKENDS = (BACKEND_OCR_OPENAI, BACKEND_OCR_OFFLINE, BACKEND_VLM)


@dataclass
class FrameConfig:
    """Tuning for the frame-extraction stage."""

    sample_fps: float = 2.0          # how many frames per second to inspect
    diff_threshold: float = 9.0      # mean pixel diff above which a "new screen" starts
    min_segment_seconds: float = 1.5 # ignore screens shorter than this (transitions)
    resize_width: int = 320          # width used for cheap frame-to-frame comparison


@dataclass
class OCRConfig:
    """Tuning for the local OCR stage."""

    languages: List[str] = field(default_factory=lambda: ["en"])
    use_gpu: bool = False
    max_workers: int = 1             # EasyOCR's Reader is reused; keep sequential
    dump_text: bool = False          # write a sidecar .txt next to each OCR'd frame


@dataclass
class OpenAIConfig:
    """Tuning for the OpenAI calls (text structuring, or the VLM backend)."""

    model: str = "gpt-4o-mini"       # cheap + strong enough to structure text
    base_url: str | None = None
    api_key: str | None = None
    max_workers: int = 4             # parallel OpenAI calls
    request_timeout: float = 300.0   # seconds per API call (bulk calls are long)
    max_retries: int = 3


@dataclass
class Config:
    """Top-level configuration passed into the pipeline."""

    backend: str = BACKEND_OCR_OPENAI
    frames: FrameConfig = field(default_factory=FrameConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    openai: OpenAIConfig = field(default_factory=OpenAIConfig)
    verbose: bool = False
    bulk: bool = True             # ocr-openai: batch frames into bulk calls
    bulk_batch_size: int = 20     # frames per bulk call (keeps each call bounded)

    @classmethod
    def from_env(cls, env_file: str | None = None) -> "Config":
        """Load configuration, reading secrets/overrides from a .env file."""
        load_dotenv(dotenv_path=env_file)  # no-op if the file is absent
        return cls(
            openai=OpenAIConfig(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                base_url=os.getenv("OPENAI_BASE_URL") or None,
                api_key=os.getenv("OPENAI_API_KEY") or None,
            ),
        )

    @property
    def needs_openai(self) -> bool:
        """True when the selected backend talks to the OpenAI API."""
        return self.backend in (BACKEND_OCR_OPENAI, BACKEND_VLM)

    @property
    def uses_local_llm(self) -> bool:
        """True when OPENAI_BASE_URL points at a local server (e.g. Ollama)."""
        url = self.openai.base_url or ""
        return any(host in url for host in ("localhost", "127.0.0.1", "0.0.0.0"))

    def validate(self) -> None:
        """Raise a clear error if the configuration is unusable."""
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"Unknown backend '{self.backend}'. "
                f"Choose one of: {', '.join(VALID_BACKENDS)}"
            )
        if self.needs_openai and not self.openai.api_key and not self.uses_local_llm:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Either:\n"
                "  - add OPENAI_API_KEY to .env, or\n"
                "  - point OPENAI_BASE_URL at a local server "
                "(e.g. http://localhost:11434/v1 for Ollama), or\n"
                "  - run fully offline with  --backend ocr-offline."
            )
