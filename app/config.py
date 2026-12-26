"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

from dotenv import load_dotenv

DEFAULT_BALE_API_BASE_URL = "https://tapi.bale.ai"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_DATA_DIR = Path("data")
DEFAULT_POLL_TIMEOUT_SECONDS = 30
DEFAULT_REQUEST_TIMEOUT_SECONDS = 20.0
DEFAULT_OPENROUTER_TIMEOUT_SECONDS = 60.0
DEFAULT_LOG_LEVEL = "INFO"

_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
# Bale tokens look like "<numeric bot id>:<token>" (Telegram-compatible).
_BALE_TOKEN_RE = re.compile(r"^\d+:[A-Za-z0-9_-]+$")


class ConfigError(RuntimeError):
    """Raised when configuration is missing or invalid.

    Messages never include secret values.
    """


@dataclass(frozen=True)
class Settings:
    bale_bot_token: str
    openrouter_api_key: str
    openrouter_model: str
    bale_api_base_url: str = DEFAULT_BALE_API_BASE_URL
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    openrouter_timeout_seconds: float = DEFAULT_OPENROUTER_TIMEOUT_SECONDS
    data_dir: Path = DEFAULT_DATA_DIR
    database_path: Path = DEFAULT_DATA_DIR / "kalayab.db"
    poll_timeout_seconds: int = DEFAULT_POLL_TIMEOUT_SECONDS
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    log_level: str = DEFAULT_LOG_LEVEL


def _parse_positive_float(env: Mapping[str, str], name: str, default: float, errors: list[str]) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        errors.append(f"{name} must be a positive number")
        return default
    if not value > 0 or value == float("inf"):
        errors.append(f"{name} must be a positive number")
        return default
    return value


def _parse_positive_int(env: Mapping[str, str], name: str, default: int, errors: list[str]) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        errors.append(f"{name} must be a positive integer")
        return default
    if value <= 0:
        errors.append(f"{name} must be a positive integer")
        return default
    return value


def _parse_https_url(
    env: Mapping[str, str], name: str, default: str, errors: list[str]
) -> str:
    raw = (env.get(name) or "").strip() or default
    parsed = urlparse(raw)
    if parsed.scheme != "https" or not parsed.netloc or parsed.query or parsed.fragment:
        errors.append(f"{name} must be a valid https URL")
        return default
    return raw.rstrip("/")


def _parse_required_string(
    env: Mapping[str, str],
    name: str,
    missing_message: str,
    errors: list[str],
) -> str:
    value = (env.get(name) or "").strip()
    if not value:
        errors.append(missing_message)
    elif any(ch.isspace() for ch in value):
        errors.append(f"{name} must not contain whitespace")
    return value


def load_settings(
    env: Mapping[str, str] | None = None,
    *,
    env_file: str | Path | None = ".env",
) -> Settings:
    """Build and validate :class:`Settings`.

    When ``env`` is not provided, variables are read from ``os.environ`` after
    loading the optional ``.env`` file. Missing or malformed values raise
    :class:`ConfigError` without echoing secret values.
    """

    if env is None:
        if env_file is not None:
            load_dotenv(env_file, override=False)
        env = os.environ

    errors: list[str] = []

    token = (env.get("BALE_BOT_TOKEN") or "").strip()
    if not token:
        errors.append("BALE_BOT_TOKEN is missing")
    elif any(ch.isspace() for ch in token) or not _BALE_TOKEN_RE.fullmatch(token):
        errors.append("BALE_BOT_TOKEN has an invalid format (expected <bot-id>:<token> from @botfather)")

    api_key = _parse_required_string(
        env, "OPENROUTER_API_KEY", "OPENROUTER_API_KEY is missing", errors
    )
    model = _parse_required_string(
        env, "OPENROUTER_MODEL", "OPENROUTER_MODEL is missing", errors
    )

    bale_base_url = _parse_https_url(env, "BALE_API_BASE_URL", DEFAULT_BALE_API_BASE_URL, errors)
    openrouter_base_url = _parse_https_url(
        env, "OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL, errors
    )

    data_dir = Path((env.get("DATA_DIR") or "").strip() or DEFAULT_DATA_DIR)
    database_path = Path((env.get("DATABASE_PATH") or "").strip() or (data_dir / "kalayab.db"))

    poll_timeout = _parse_positive_int(
        env, "POLL_TIMEOUT_SECONDS", DEFAULT_POLL_TIMEOUT_SECONDS, errors
    )
    request_timeout = _parse_positive_float(
        env, "REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS, errors
    )
    openrouter_timeout = _parse_positive_float(
        env, "OPENROUTER_TIMEOUT_SECONDS", DEFAULT_OPENROUTER_TIMEOUT_SECONDS, errors
    )

    log_level = (env.get("LOG_LEVEL") or DEFAULT_LOG_LEVEL).strip().upper() or DEFAULT_LOG_LEVEL
    if log_level not in _LOG_LEVELS:
        errors.append("LOG_LEVEL must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL")

    if errors:
        raise ConfigError("Invalid configuration: " + "; ".join(errors))

    return Settings(
        bale_bot_token=token,
        openrouter_api_key=api_key,
        openrouter_model=model,
        bale_api_base_url=bale_base_url,
        openrouter_base_url=openrouter_base_url,
        openrouter_timeout_seconds=openrouter_timeout,
        data_dir=data_dir,
        database_path=database_path,
        poll_timeout_seconds=poll_timeout,
        request_timeout_seconds=request_timeout,
        log_level=log_level,
    )
