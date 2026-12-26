"""Logging setup shared by the application entry point."""

from __future__ import annotations

import logging


def configure_logging(level: str) -> None:
    """Configure root logging and silence noisy HTTP client loggers.

    ``httpx`` logs full request URLs at INFO level, and the Bale bot token is
    part of that URL. Their loggers are therefore raised to WARNING so the
    token never reaches log files.
    """

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # The OpenAI SDK uses httpx2 under the hood; silence its request logs too.
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore2").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    # aiosqlite logs SQL statements and bound parameters (user data) at DEBUG.
    logging.getLogger("aiosqlite").setLevel(logging.WARNING)
