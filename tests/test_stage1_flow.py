"""Stage 1 acceptance: Bale bot client + handler + polling work end to end."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from app.bot.client import BaleBot
from app.bot.handlers import WELCOME_TEXT, BotHandler
from app.bot.polling import poll_updates

TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcd"
BASE = "https://tapi.bale.ai"


class _UnusedAgent:
    async def reply(self, user_id: int, text: str) -> str:
        raise AssertionError("agent must not be called for /start")


class _FakeProfiles:
    async def upsert_from_bale(self, user):
        return None


async def test_stage1_start_message_round_trip_over_mocked_bale_api():
    stop = asyncio.Event()
    seen: list[tuple[str, dict[str, Any]]] = []
    get_updates_calls = 0

    def transport_handler(request: httpx.Request) -> httpx.Response:
        nonlocal get_updates_calls
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content or b"{}")
        seen.append((method, body))

        if method == "getMe":
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": {
                        "id": 42,
                        "is_bot": True,
                        "first_name": "Kalayab",
                        "username": "kalayab_bot",
                    },
                },
            )
        if method == "getUpdates":
            get_updates_calls += 1
            if get_updates_calls == 1:
                return httpx.Response(
                    200,
                    json={
                        "ok": True,
                        "result": [
                            {
                                "update_id": 100,
                                "message": {
                                    "message_id": 1,
                                    "from": {
                                        "id": 777,
                                        "is_bot": False,
                                        "first_name": "سارا",
                                    },
                                    "chat": {"id": 777, "type": "private"},
                                    "text": "/start",
                                },
                            }
                        ],
                    },
                )
            stop.set()
            return httpx.Response(200, json={"ok": True, "result": []})
        if method == "sendMessage":
            return httpx.Response(
                200,
                json={"ok": True, "result": {"message_id": 2, "text": body["text"]}},
            )
        raise AssertionError(f"Unexpected Bale method: {method}")

    bot = BaleBot(
        TOKEN,
        base_url=BASE,
        poll_timeout_seconds=1,
        transport=httpx.MockTransport(transport_handler),
    )
    try:
        me = await bot.get_me()
        assert me["username"] == "kalayab_bot"
        await asyncio.wait_for(
            poll_updates(bot, BotHandler(bot, _UnusedAgent(), _FakeProfiles()), stop_event=stop),
            timeout=5,
        )
    finally:
        await bot.aclose()

    methods = [method for method, _ in seen]
    assert methods == ["getMe", "getUpdates", "getUpdates", "sendMessage"]
    sent = [body for method, body in seen if method == "sendMessage"]
    assert sent == [{"chat_id": 777, "text": WELCOME_TEXT}]
