"""Stage 3 acceptance: Bale message -> ConversationAgent -> OpenRouter -> Bale reply."""

from __future__ import annotations

import json
from typing import Any

import httpx
import httpx2

from app.agent.core import ConversationAgent, OpenRouterClient
from app.agent.prompts import SYSTEM_PROMPT
from app.bot.client import BaleBot
from app.bot.handlers import AI_UNAVAILABLE_TEXT, BotHandler

BALE_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcd"
OPENROUTER_KEY = "sk-or-v1-test-key-for-stage3"
OPENROUTER_MODEL = "test/model"
BALE_BASE = "https://tapi.bale.ai"
OPENROUTER_BASE = "https://openrouter.ai/api/v1"


def openrouter_completion(content: str) -> dict[str, Any]:
    return {
        "id": "gen-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": OPENROUTER_MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def bale_message_update(update_id: int, user_id: int, text: str) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "from": {"id": user_id, "is_bot": False, "first_name": "کاربر"},
            "chat": {"id": user_id, "type": "private"},
            "text": text,
        },
    }


def build_stack(
    *,
    openrouter_handler: Any,
    bale_sent: list[dict[str, Any]],
) -> tuple[BotHandler, BaleBot, OpenRouterClient, httpx2.AsyncClient]:
    def bale_handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content or b"{}")
        if method == "sendMessage":
            bale_sent.append(body)
            return httpx.Response(200, json={"ok": True, "result": {"message_id": len(bale_sent)}})
        raise AssertionError(f"Unexpected Bale method: {method}")

    bale_bot = BaleBot(
        BALE_TOKEN,
        base_url=BALE_BASE,
        request_timeout_seconds=5,
        transport=httpx.MockTransport(bale_handler),
    )
    openrouter_http = httpx2.AsyncClient(transport=httpx2.MockTransport(openrouter_handler))
    ai_client = OpenRouterClient(
        api_key=OPENROUTER_KEY,
        model=OPENROUTER_MODEL,
        base_url=OPENROUTER_BASE,
        timeout_seconds=5,
        max_retries=0,
        http_client=openrouter_http,
    )
    class _FakeProfiles:
        async def upsert_from_bale(self, user: Any) -> None:
            return None

    handler = BotHandler(bale_bot, ConversationAgent(ai_client), _FakeProfiles())
    return handler, bale_bot, ai_client, openrouter_http


async def test_two_persian_turns_round_trip_with_history():
    bale_sent: list[dict[str, Any]] = []
    openrouter_bodies: list[dict[str, Any]] = []
    replies = [
        "سلام! خوش آمدید. خریدار هستید یا فروشنده؟",
        "چه گوشی‌ای مد نظرتان است و بودجه‌تان چقدر است؟",
    ]

    def openrouter_handler(request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == f"{OPENROUTER_BASE}/chat/completions"
        assert request.headers["authorization"] == f"Bearer {OPENROUTER_KEY}"
        openrouter_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=openrouter_completion(replies[len(openrouter_bodies) - 1]))

    handler, bale_bot, ai_client, openrouter_http = build_stack(
        openrouter_handler=openrouter_handler, bale_sent=bale_sent
    )
    try:
        await handler(bale_message_update(1, 501, "سلام"))
        await handler(bale_message_update(2, 501, "خریدارم، گوشی می‌خواهم"))
    finally:
        await ai_client.aclose()
        await openrouter_http.aclose()
        await bale_bot.aclose()

    assert [item["text"] for item in bale_sent] == replies
    assert [item["chat_id"] for item in bale_sent] == [501, 501]

    assert len(openrouter_bodies) == 2
    first_messages = openrouter_bodies[0]["messages"]
    assert first_messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "سلام"},
    ]
    second_messages = openrouter_bodies[1]["messages"]
    assert second_messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "سلام"},
        {"role": "assistant", "content": replies[0]},
        {"role": "user", "content": "خریدارم، گوشی می‌خواهم"},
    ]
    for body in openrouter_bodies:
        assert body["model"] == OPENROUTER_MODEL
        assert body["max_tokens"] == 700


async def test_users_do_not_share_context_through_full_stack():
    bale_sent: list[dict[str, Any]] = []
    openrouter_bodies: list[dict[str, Any]] = []

    def openrouter_handler(request: httpx2.Request) -> httpx2.Response:
        openrouter_bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=openrouter_completion("پاسخ"))

    handler, bale_bot, ai_client, openrouter_http = build_stack(
        openrouter_handler=openrouter_handler, bale_sent=bale_sent
    )
    try:
        await handler(bale_message_update(1, 11, "راز کاربر اول"))
        await handler(bale_message_update(2, 22, "سلام از کاربر دوم"))
    finally:
        await ai_client.aclose()
        await openrouter_http.aclose()
        await bale_bot.aclose()

    second_messages = openrouter_bodies[1]["messages"]
    assert second_messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "سلام از کاربر دوم"},
    ]
    assert [item["chat_id"] for item in bale_sent] == [11, 22]


async def test_openrouter_failure_sends_persian_fallback_to_bale():
    bale_sent: list[dict[str, Any]] = []

    def openrouter_handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            500,
            json={"error": {"message": "Internal server error", "code": 500}},
        )

    handler, bale_bot, ai_client, openrouter_http = build_stack(
        openrouter_handler=openrouter_handler, bale_sent=bale_sent
    )
    try:
        await handler(bale_message_update(1, 501, "سلام"))
    finally:
        await ai_client.aclose()
        await openrouter_http.aclose()
        await bale_bot.aclose()

    assert bale_sent == [{"chat_id": 501, "text": AI_UNAVAILABLE_TEXT}]
