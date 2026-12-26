from __future__ import annotations

from pathlib import Path

import pytest

from app.config import ConfigError, load_settings

TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcd"
API_KEY = "sk-or-v1-test"


def base_env(**overrides: str) -> dict[str, str]:
    env = {
        "BALE_BOT_TOKEN": TOKEN,
        "OPENROUTER_API_KEY": API_KEY,
        "OPENROUTER_MODEL": "openai/gpt-4o-mini",
    }
    env.update(overrides)
    return env


def test_valid_settings_with_all_values():
    settings = load_settings(
        base_env(
            LOG_LEVEL="debug",
            OPENROUTER_MODEL="anthropic/claude-3.5-haiku",
            OPENROUTER_TIMEOUT_SECONDS="45",
        )
    )

    assert settings.bale_bot_token == TOKEN
    assert settings.bale_api_base_url == "https://tapi.bale.ai"
    assert settings.openrouter_api_key == API_KEY
    assert settings.openrouter_model == "anthropic/claude-3.5-haiku"
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_timeout_seconds == 45.0
    assert settings.poll_timeout_seconds == 30
    assert settings.request_timeout_seconds == 20.0
    assert settings.log_level == "DEBUG"
    assert settings.data_dir == Path("data")
    assert settings.database_path == Path("data") / "kalayab.db"


def test_optional_values_use_defaults():
    settings = load_settings(base_env())

    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_timeout_seconds == 60.0
    assert settings.log_level == "INFO"


def test_missing_token_is_rejected():
    env = base_env()
    del env["BALE_BOT_TOKEN"]
    with pytest.raises(ConfigError) as exc_info:
        load_settings(env)
    assert "BALE_BOT_TOKEN is missing" in str(exc_info.value)


def test_missing_openrouter_values_are_rejected():
    with pytest.raises(ConfigError) as exc_info:
        load_settings({"BALE_BOT_TOKEN": TOKEN})
    message = str(exc_info.value)
    assert "OPENROUTER_API_KEY is missing" in message
    assert "OPENROUTER_MODEL is missing" in message

    with pytest.raises(ConfigError) as exc_info:
        load_settings({"BALE_BOT_TOKEN": TOKEN, "OPENROUTER_MODEL": "openai/gpt-4o-mini"})
    assert "OPENROUTER_API_KEY is missing" in str(exc_info.value)

    with pytest.raises(ConfigError) as exc_info:
        load_settings({"BALE_BOT_TOKEN": TOKEN, "OPENROUTER_API_KEY": API_KEY})
    assert "OPENROUTER_MODEL is missing" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_token",
    [
        "not-a-token",
        "123456789:",
        ":ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "123456789:ABC DEF GHI",
        "123456789:ABC/DEF",
    ],
)
def test_invalid_token_format_is_rejected_without_echoing_it(bad_token: str):
    with pytest.raises(ConfigError) as exc_info:
        load_settings(base_env(BALE_BOT_TOKEN=bad_token))
    message = str(exc_info.value)
    assert "BALE_BOT_TOKEN has an invalid format" in message
    assert bad_token not in message


def test_token_with_surrounding_whitespace_is_stripped():
    settings = load_settings(base_env(BALE_BOT_TOKEN=f"  {TOKEN}  "))
    assert settings.bale_bot_token == TOKEN


@pytest.mark.parametrize("value", ["sk-or-v1-bad key", "sk-or-v1-bad\tkey"])
def test_openrouter_api_key_with_whitespace_is_rejected_without_echoing_it(value: str):
    with pytest.raises(ConfigError) as exc_info:
        load_settings(base_env(OPENROUTER_API_KEY=value))
    message = str(exc_info.value)
    assert "OPENROUTER_API_KEY must not contain whitespace" in message
    assert value not in message


def test_openrouter_model_with_whitespace_is_rejected():
    with pytest.raises(ConfigError) as exc_info:
        load_settings(base_env(OPENROUTER_MODEL="openai/gpt 4o"))
    assert "OPENROUTER_MODEL must not contain whitespace" in str(exc_info.value)


@pytest.mark.parametrize("bad_url", ["http://tapi.bale.ai", "tapi.bale.ai", "https://", "https://tapi.bale.ai?x=1"])
def test_bale_base_url_must_be_https(bad_url: str):
    with pytest.raises(ConfigError) as exc_info:
        load_settings(base_env(BALE_API_BASE_URL=bad_url))
    assert "BALE_API_BASE_URL" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_url",
    ["http://openrouter.ai/api/v1", "openrouter.ai/api/v1", "https://", "https://openrouter.ai/api/v1?x=1"],
)
def test_openrouter_base_url_must_be_https(bad_url: str):
    with pytest.raises(ConfigError) as exc_info:
        load_settings(base_env(OPENROUTER_BASE_URL=bad_url))
    assert "OPENROUTER_BASE_URL" in str(exc_info.value)


def test_base_urls_have_trailing_slash_removed():
    settings = load_settings(
        base_env(
            BALE_API_BASE_URL="https://bale.example/",
            OPENROUTER_BASE_URL="https://openrouter.example/api/v1/",
        )
    )
    assert settings.bale_api_base_url == "https://bale.example"
    assert settings.openrouter_base_url == "https://openrouter.example/api/v1"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("POLL_TIMEOUT_SECONDS", "0"),
        ("POLL_TIMEOUT_SECONDS", "-1"),
        ("POLL_TIMEOUT_SECONDS", "1.5"),
        ("POLL_TIMEOUT_SECONDS", "abc"),
        ("REQUEST_TIMEOUT_SECONDS", "0"),
        ("REQUEST_TIMEOUT_SECONDS", "nan"),
        ("REQUEST_TIMEOUT_SECONDS", "inf"),
        ("OPENROUTER_TIMEOUT_SECONDS", "0"),
        ("OPENROUTER_TIMEOUT_SECONDS", "-5"),
        ("OPENROUTER_TIMEOUT_SECONDS", "nan"),
        ("OPENROUTER_TIMEOUT_SECONDS", "inf"),
        ("OPENROUTER_TIMEOUT_SECONDS", "abc"),
    ],
)
def test_invalid_timeouts_are_rejected(name: str, value: str):
    with pytest.raises(ConfigError) as exc_info:
        load_settings(base_env(**{name: value}))
    assert name in str(exc_info.value)


def test_invalid_log_level_is_rejected():
    with pytest.raises(ConfigError) as exc_info:
        load_settings(base_env(LOG_LEVEL="VERBOSE"))
    assert "LOG_LEVEL" in str(exc_info.value)


def test_custom_data_paths_are_supported():
    settings = load_settings(base_env(DATA_DIR="custom-data"))
    assert settings.data_dir == Path("custom-data")
    assert settings.database_path == Path("custom-data") / "kalayab.db"

    settings = load_settings(
        base_env(DATA_DIR="custom-data", DATABASE_PATH="elsewhere/kalayab.sqlite")
    )
    assert settings.database_path == Path("elsewhere/kalayab.sqlite")


def test_env_file_is_loaded_when_env_mapping_not_given(tmp_path, monkeypatch):
    keys = (
        "BALE_BOT_TOKEN",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
        "OPENROUTER_BASE_URL",
        "OPENROUTER_TIMEOUT_SECONDS",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"BALE_BOT_TOKEN={TOKEN}\nOPENROUTER_API_KEY=sk-or-v1-file\nOPENROUTER_MODEL=test/model\n",
        encoding="utf-8",
    )

    settings = load_settings(env_file=env_file)

    assert settings.bale_bot_token == TOKEN
    assert settings.openrouter_api_key == "sk-or-v1-file"
    assert settings.openrouter_model == "test/model"
