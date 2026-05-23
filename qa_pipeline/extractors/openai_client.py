"""Shared OpenAI client construction.

Keeps client/retry/timeout setup in one place so every OpenAI-backed
extractor is configured identically.

The ``openai`` package is imported lazily inside :func:`build_client` so the
fully-offline backend (``ocr-offline``) works even when ``openai`` is not
installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..config import OpenAIConfig

if TYPE_CHECKING:  # for type checkers only - not imported at runtime
    from openai import OpenAI


def build_client(config: OpenAIConfig) -> "OpenAI":
    """Construct an OpenAI client from an OpenAIConfig.

    The SDK handles retries and exponential back-off internally.
    """
    # A local OpenAI-compatible server (Ollama, vLLM, LM Studio, ...) usually
    # ignores the API key but the SDK still requires *some* string. Auto-fill
    # a placeholder when the user has pointed base_url at a local endpoint.
    api_key = config.api_key or ("local" if _is_local_base_url(config.base_url) else None)
    if not api_key:
        raise ValueError(
            "OpenAIConfig.api_key is required. Set OPENAI_API_KEY, or point "
            "OPENAI_BASE_URL at a local server (e.g. http://localhost:11434/v1)."
        )
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "The 'openai' package is required for this backend. Install it "
            "with `pip install openai`, or use --backend ocr-offline."
        ) from exc
    return OpenAI(
        api_key=api_key,
        base_url=config.base_url,
        timeout=config.request_timeout,
        max_retries=config.max_retries,
    )


def _is_local_base_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    return any(host in base_url for host in ("localhost", "127.0.0.1", "0.0.0.0"))
