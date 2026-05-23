"""Small logging helper so every module logs in a consistent style."""

from __future__ import annotations

import logging

_CONFIGURED = False


def configure_logging(verbose: bool = False, log_file: str | None = None) -> None:
    """Configure root logging once. Safe to call multiple times.

    If ``log_file`` is given, full-detail logs are also written there
    (always at DEBUG level so the file captures everything for debugging,
    even when the console is at INFO).
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s  %(levelname)-7s  %(name)s  %(message)s"
    datefmt = "%H:%M:%S"

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if log_file else level)

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(logging.Formatter(fmt, datefmt))
    root.addHandler(console)

    if log_file:
        import os
        log_dir = os.path.dirname(os.path.abspath(log_file))
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-7s  %(name)s  %(message)s")
        )
        root.addHandler(file_handler)
        root.debug("Logging to file: %s", log_file)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
