from __future__ import annotations

import json
from typing import Any, Callable

import httpx
import pytest

from app.bot.client import BaleAPIError, BaleBot, BaleConnectionError

TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcd"
BASE = "https://tapi.bale.ai"


def make_bot(handler: Callable[[httpx.Request], httpx.Response]) -> BaleBot:
    return BaleBot(TOKEN, base_url=BASE, transport=httpx.MockTransport(handler))


def json_response(payload: dict[str, Any], status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code, json=payload)


async def test_get_me_posts_to_documented_url_and_returns_result():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return json_response({"ok": True, "result": {"id": 42, "is_bot": True, "first_name": "Kalayab", "username": "kalayab_bot"}})

    bot = make_bot(handler)
    try:
        me = await bot.get_me()
    finally:
        await bot.aclose()

    assert me["id"] == 42
    assert me["username"] == "kalayab_bot"
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == f"{BASE}/bot{TOKEN}/getMe"
    assert json.loads(request.content or b"{}") == {}


async def test_get_updates_sends_offset_limit_and_timeout():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return json_response({"ok": True, "result": [{"update_id": 7, "message": {"message_id": 1}}]})

    bot = BaleBot(TOKEN, base_url=BASE, poll_timeout_seconds=12, transport=httpx.MockTransport(handler))
    try:
        updates = await bot.get_updates(offset=5, limit=50)
    finally:
        await bot.aclose()

    assert updates == [{"update_id": 7, "message": {"message_id": 1}}]
    body = json.loads(seen[0].content)
    assert str(seen[0].url).endswith("/getUpdates")
    assert body == {"limit": 50, "timeout": 12, "offset": 5}


async def test_get_updates_without_offset_omits_offset():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return json_response({"ok": True, "result": []})

    bot = make_bot(handler)
    try:
        assert await bot.get_updates(timeout=1) == []
    finally:
        await bot.aclose()

    body = json.loads(seen[0].content)
    assert "offset" not in body
    assert body["timeout"] == 1


async def test_get_updates_filters_non_dict_items():
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"ok": True, "result": [{"update_id": 1}, "junk", 3, None]})

    bot = make_bot(handler)
    try:
        assert await bot.get_updates(timeout=1) == [{"update_id": 1}]
    finally:
        await bot.aclose()


async def test_send_message_omits_optional_fields_and_sends_required_ones():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return json_response({"ok": True, "result": {"message_id": 10, "text": "سلام"}})

    bot = make_bot(handler)
    try:
        result = await bot.send_message(99, "سلام")
    finally:
        await bot.aclose()

    assert result["message_id"] == 10
    assert json.loads(seen[0].content) == {"chat_id": 99, "text": "سلام"}
    assert str(seen[0].url).endswith("/sendMessage")


async def test_send_message_includes_optional_fields_when_given():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return json_response({"ok": True, "result": {"message_id": 10}})

    bot = make_bot(handler)
    try:
        await bot.send_message(
            99,
            "سلام",
            reply_to_message_id=5,
            reply_markup={"inline_keyboard": [[{"text": "بله", "callback_data": "yes"}]]},
        )
    finally:
        await bot.aclose()

    body = json.loads(seen[0].content)
    assert body["reply_to_message_id"] == 5
    assert body["reply_markup"]["inline_keyboard"][0][0]["callback_data"] == "yes"


async def test_api_error_is_raised_with_code_and_description_without_token():
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"ok": False, "error_code": 400, "description": "Bad Request: chat not found"})

    bot = make_bot(handler)
    try:
        with pytest.raises(BaleAPIError) as exc_info:
            await bot.send_message(1, "hi")
    finally:
        await bot.aclose()

    error = exc_info.value
    assert error.method == "sendMessage"
    assert error.error_code == 400
    assert "chat not found" in str(error)
    assert TOKEN not in str(error)


async def test_ok_false_without_error_code_uses_http_status():
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"ok": False, "description": "Unauthorized"}, status_code=401)

    bot = make_bot(handler)
    try:
        with pytest.raises(BaleAPIError) as exc_info:
            await bot.get_me()
    finally:
        await bot.aclose()

    assert exc_info.value.error_code == 401


async def test_non_json_response_raises_connection_error_without_token():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="<html>Bad Gateway</html>")

    bot = make_bot(handler)
    try:
        with pytest.raises(BaleConnectionError) as exc_info:
            await bot.get_me()
    finally:
        await bot.aclose()

    assert "invalid response" in str(exc_info.value)
    assert TOKEN not in str(exc_info.value)


@pytest.mark.parametrize("method", ["getMe", "getUpdates", "sendMessage", "getMe", "getUpdates"])
@pytest.mark.parametrize("result", [None, "unexpected", 123])
async def test_unexpected_result_shape_raises_connection_error(method: str, result: Any):
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"ok": True, "result": result})

    bot = make_bot(handler)
    try:
        with pytest.raises(BaleConnectionError) as exc_info:
            if method == "getMe":
                await bot.get_me()
            elif method == "getUpdates":
                await bot.get_updates(timeout=1)
            else:
                await bot.send_message(1, "x")
    finally:
        await bot.aclose()

    assert method in str(exc_info.value)
    assert TOKEN not in str(exc_info.value)


@pytest.mark.parametrize(
    "exception_factory",
    [
        lambda request: httpx.ConnectError("connection refused", request=request),
        lambda request: httpx.ReadTimeout("timed out", request=request),
        lambda request: httpx.RemoteProtocolError("bad protocol", request=request),
    ],
)
async def test_network_errors_are_wrapped_without_token(exception_factory):
    def handler(request: httpx.Request) -> httpx.Response:
        raise exception_factory(request)

    bot = make_bot(handler)
    try:
        with pytest.raises(BaleConnectionError) as exc_info:
            await bot.get_me()
    finally:
        await bot.aclose()

    assert "getMe" in str(exc_info.value)
    assert TOKEN not in str(exc_info.value)
    assert TOKEN not in repr(exc_info.value)


def test_invalid_token_is_rejected_at_construction():
    with pytest.raises(ValueError):
        BaleBot("")
    with pytest.raises(ValueError):
        BaleBot("no-colon")
