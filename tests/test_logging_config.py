from __future__ import annotations

import logging

from app.logging_config import configure_logging


def test_configure_logging_blocks_http_and_sdk_info_logs():
    configure_logging("DEBUG")

    for name in ("httpx", "httpcore", "httpx2", "httpcore2", "openai", "aiosqlite"):
        assert logging.getLogger(name).level == logging.WARNING, name
    assert logging.getLogger().level == logging.DEBUG
