"""Stage 2 tests: OpenRouter integration through the OpenAI SDK."""

from __future__ import annotations

import json
import logging
from typing import Any, Callable

import httpx2
import pytest

from app.agent.core import (
    OPENROUTER_BASE_URL,
    AgentResponseError,
    AgentTimeoutError,
    AgentUnavailableError,
    OpenRouterClient,
)
from app.config import load_settings

TEST_KEY = "sk-or-v1-secret-test-key-123456"
TEST_MODEL = "openai/gpt-4o-mini"


def completion_payload(content: Any = "سلام! چطور می‌توانم کمکتان کنم؟") -> dict[str, Any]:
    return {
        "id": "gen-test-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": TEST_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }


def json_response(payload: dict[str, Any], status_code: int = 200) -> httpx2.Response:
    return httpx2.Response(status_code, json=payload)


def make_client(
    handler: Callable[[httpx2.Request], httpx2.Response],
    *,
    model: str = TEST_MODEL,
    base_url: str = OPENROUTER_BASE_URL,
    timeout_seconds: float = 5.0,
) -> tuple[OpenRouterClient, httpx2.AsyncClient]:
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = OpenRouterClient(
        api_key=TEST_KEY,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        max_retries=0,
        http_client=http_client,
    )
    return client, http_client


async def test_complete_calls_openrouter_with_expected_request_and_parses_reply():
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return json_response(completion_payload("  سلام! در خدمتم.  "))

    client, http_client = make_client(handler)
    try:
        reply = await client.complete(
            [
                {"role": "system", "content": "تو کالیاب هستی."},
                {"role": "user", "content": "سلام"},
            ]
        )
    finally:
        await client.aclose()
        await http_client.aclose()

    assert reply == "سلام! در خدمتم."
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == f"{OPENROUTER_BASE_URL}/chat/completions"
    assert request.headers["authorization"] == f"Bearer {TEST_KEY}"
    assert request.headers["x-title"] == "Kalayab"
    assert request.headers["content-type"].startswith("application/json")
    body = json.loads(request.content)
    assert body == {
        "model": TEST_MODEL,
        "messages": [
            {"role": "system", "content": "تو کالیاب هستی."},
            {"role": "user", "content": "سلام"},
        ],
        "temperature": 0.4,
    }


async def test_complete_optional_parameters_are_forwarded_only_when_set():
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return json_response(completion_payload("ok"))

    client, http_client = make_client(handler)
    try:
        await client.complete([{"role": "user", "content": "a"}], temperature=None)
        await client.complete(
            [{"role": "user", "content": "b"}], temperature=0.2, max_tokens=256
        )
    finally:
        await client.aclose()
        await http_client.aclose()

    first = json.loads(seen[0].content)
    second = json.loads(seen[1].content)
    assert "temperature" not in first
    assert "max_tokens" not in first
    assert second["temperature"] == 0.2
    assert second["max_tokens"] == 256


async def test_complete_handles_content_returned_as_text_parts():
    def handler(request: httpx2.Request) -> httpx2.Response:
        return json_response(
            completion_payload(
                [
                    {"type": "text", "text": "سلام "},
                    {"type": "text", "text": "دنیا"},
                ]
            )
        )

    client, http_client = make_client(handler)
    try:
        reply = await client.complete([{"role": "user", "content": "سلام"}])
    finally:
        await client.aclose()
        await http_client.aclose()

    assert reply == "سلام دنیا"


@pytest.mark.parametrize(
    "payload",
    [
        completion_payload(""),
        completion_payload("   \n  "),
        completion_payload(None),
        {
            "id": "gen-test-2",
            "object": "chat.completion",
            "created": 1700000000,
            "model": TEST_MODEL,
            "choices": [],
        },
    ],
)
async def test_complete_rejects_unusable_responses(payload: dict[str, Any]):
    def handler(request: httpx2.Request) -> httpx2.Response:
        return json_response(payload)

    client, http_client = make_client(handler)
    try:
        with pytest.raises(AgentResponseError):
            await client.complete([{"role": "user", "content": "سلام"}])
    finally:
        await client.aclose()
        await http_client.aclose()


@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (401, {"error": {"message": "No auth credentials found", "code": 401}}),
        (402, {"error": {"message": "Insufficient credits", "code": 402}}),
        (404, {"error": {"message": "Model not found", "code": 404}}),
        (429, {"error": {"message": "Rate limit exceeded", "code": 429}}),
        (500, {"error": {"message": "Internal server error", "code": 500}}),
        (503, {"error": {"message": "Provider unavailable", "code": 503}}),
    ],
)
async def test_provider_http_errors_are_wrapped_without_leaking_secrets(
    status_code: int, body: dict[str, Any], caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.DEBUG)

    def handler(request: httpx2.Request) -> httpx2.Response:
        return json_response(body, status_code=status_code)

    client, http_client = make_client(handler)
    try:
        with pytest.raises(AgentUnavailableError) as exc_info:
            await client.complete([{"role": "user", "content": "سلام"}])
    finally:
        await client.aclose()
        await http_client.aclose()

    error = exc_info.value
    assert error.status_code == status_code
    assert str(status_code) in str(error)
    assert TEST_KEY not in str(error)
    assert TEST_KEY not in repr(error)
    assert TEST_KEY not in caplog.text


async def test_connection_error_is_wrapped_without_leaking_secrets(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)
    called = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal called
        called += 1
        raise httpx2.ConnectError("connection refused", request=request)

    client, http_client = make_client(handler)
    try:
        with pytest.raises(AgentUnavailableError) as exc_info:
            await client.complete([{"role": "user", "content": "سلام"}])
    finally:
        await client.aclose()
        await http_client.aclose()

    assert called == 1
    assert exc_info.value.status_code is None
    assert TEST_KEY not in str(exc_info.value)
    assert TEST_KEY not in caplog.text


async def test_timeout_is_reported_as_agent_timeout(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)

    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("too slow", request=request)

    client, http_client = make_client(handler)
    try:
        with pytest.raises(AgentTimeoutError):
            await client.complete([{"role": "user", "content": "سلام"}])
    finally:
        await client.aclose()
        await http_client.aclose()

    assert TEST_KEY not in caplog.text


async def test_from_settings_uses_configured_model_url_and_timeout():
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return json_response(completion_payload("ok"))

    settings = load_settings(
        {
            "BALE_BOT_TOKEN": "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcd",
            "OPENROUTER_API_KEY": TEST_KEY,
            "OPENROUTER_MODEL": "custom/model-v1",
            "OPENROUTER_BASE_URL": "https://openrouter.example/api/v1/",
            "OPENROUTER_TIMEOUT_SECONDS": "15",
        }
    )
    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    client = OpenRouterClient.from_settings(settings, http_client=http_client, max_retries=0)
    try:
        assert await client.complete([{"role": "user", "content": "سلام"}]) == "ok"
    finally:
        await client.aclose()
        await http_client.aclose()

    assert str(seen[0].url) == "https://openrouter.example/api/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body["model"] == "custom/model-v1"
    assert repr(client) == "OpenRouterClient(model='custom/model-v1')"


async def test_closed_client_rejects_requests():
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return json_response(completion_payload("ok"))

    client, http_client = make_client(handler)
    await client.aclose()
    await client.aclose()  # closing twice is harmless

    with pytest.raises(AgentUnavailableError):
        await client.complete([{"role": "user", "content": "سلام"}])
    assert seen == []
    await http_client.aclose()


async def test_invalid_inputs_are_rejected_before_any_request():
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return json_response(completion_payload("ok"))

    client, http_client = make_client(handler)
    try:
        with pytest.raises(ValueError):
            await client.complete([])
        with pytest.raises(ValueError):
            await client.complete([{"role": "user", "content": "x"}], max_tokens=0)
        with pytest.raises(ValueError):
            await client.complete([{"role": "user", "content": "x"}], max_tokens=-5)
    finally:
        await client.aclose()
        await http_client.aclose()

    assert seen == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": "", "model": TEST_MODEL},
        {"api_key": TEST_KEY, "model": ""},
        {"api_key": TEST_KEY, "model": TEST_MODEL, "timeout_seconds": 0},
        {"api_key": TEST_KEY, "model": TEST_MODEL, "max_retries": -1},
    ],
)
def test_constructor_validates_arguments(kwargs: dict[str, Any]):
    with pytest.raises(ValueError):
        OpenRouterClient(**kwargs)
