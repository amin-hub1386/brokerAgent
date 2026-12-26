"""Stage 4 acceptance: profiles and conversation history persist across restarts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import httpx2

from app.agent.core import ConversationAgent, OpenRouterClient
from app.agent.prompts import SYSTEM_PROMPT
from app.bot.client import BaleBot
from app.bot.handlers import AI_UNAVAILABLE_TEXT, WELCOME_TEXT, BotHandler
from app.database.db import Database
from app.database.history import SQLiteHistoryStore
from app.database.users import UserRepository

BALE_TOKEN = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcd"
OPENROUTER_KEY = "sk-or-v1-test-key-for-stage4"
OPENROUTER_MODEL = "test/model"
BALE_BASE = "https://tapi.bale.ai"


def completion(content: str) -> dict[str, Any]:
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


def message_update(
    update_id: int,
    user_id: int,
    text: str,
    *,
    username: str | None = None,
    first_name: str = "کاربر",
) -> dict[str, Any]:
    sender: dict[str, Any] = {"id": user_id, "is_bot": False, "first_name": first_name}
    if username is not None:
        sender["username"] = username
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "from": sender,
            "chat": {"id": user_id, "type": "private"},
            "text": text,
        },
    }


class Stack:
    """Wires real DB + repositories + agent + handler against mocked HTTP APIs."""

    def __init__(
        self,
        db_path: Path,
        *,
        sent: list[dict[str, Any]],
        bodies: list[dict[str, Any]],
        replies: list[str],
        fail_openrouter: bool = False,
    ) -> None:
        self.db_path = db_path
        self.sent = sent
        self.bodies = bodies
        self.replies = replies
        self.fail_openrouter = fail_openrouter
        self.db = Database(db_path)
        self.http_client: httpx2.AsyncClient | None = None
        self.ai_client: OpenRouterClient | None = None
        self.bot: BaleBot | None = None
        self.handler: BotHandler | None = None

    async def __aenter__(self) -> Stack:
        await self.db.connect()

        def bale_handler(request: httpx.Request) -> httpx.Response:
            method = request.url.path.rsplit("/", 1)[-1]
            body = json.loads(request.content or b"{}")
            if method == "sendMessage":
                self.sent.append(body)
                return httpx.Response(200, json={"ok": True, "result": {"message_id": len(self.sent)}})
            raise AssertionError(f"Unexpected Bale method: {method}")

        def openrouter_handler(request: httpx2.Request) -> httpx2.Response:
            self.bodies.append(json.loads(request.content))
            if self.fail_openrouter:
                return httpx2.Response(500, json={"error": {"message": "boom", "code": 500}})
            return httpx2.Response(
                200, json=completion(self.replies[len(self.bodies) - 1])
            )

        self.bot = BaleBot(
            BALE_TOKEN,
            base_url=BALE_BASE,
            request_timeout_seconds=5,
            transport=httpx.MockTransport(bale_handler),
        )
        self.http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(openrouter_handler))
        self.ai_client = OpenRouterClient(
            api_key=OPENROUTER_KEY,
            model=OPENROUTER_MODEL,
            timeout_seconds=5,
            max_retries=0,
            http_client=self.http_client,
        )
        users = UserRepository(self.db)
        agent = ConversationAgent(self.ai_client, history=SQLiteHistoryStore(self.db))
        self.handler = BotHandler(self.bot, agent, users)
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        if self.ai_client is not None:
            await self.ai_client.aclose()
        if self.http_client is not None:
            await self.http_client.aclose()
        if self.bot is not None:
            await self.bot.aclose()
        await self.db.close()


async def test_conversation_and_profile_persist_across_restart(tmp_path: Path):
    db_path = tmp_path / "kalayab.db"
    sent: list[dict[str, Any]] = []
    bodies: list[dict[str, Any]] = []
    replies = [
        "سلام! خوش آمدید. خریدار هستید یا فروشنده؟",
        "چه گوشی‌ای می‌خواهید؟",
        "سلام کاربر دوم!",
    ]

    # First run: one turn, then the whole stack (including the DB) is closed.
    async with Stack(db_path, sent=sent, bodies=bodies, replies=replies) as stack:
        assert stack.handler is not None
        await stack.handler(
            message_update(1, 501, "سلام", username="sara", first_name="سارا")
        )
        assert len(bodies) == 1

    # Second run: fresh objects and a fresh DB connection on the same file.
    async with Stack(db_path, sent=sent, bodies=bodies, replies=replies) as stack:
        assert stack.handler is not None
        await stack.handler(
            message_update(2, 501, "خریدارم، گوشی می‌خواهم", username="sara", first_name="سارا")
        )
        await stack.handler(message_update(3, 502, "سلام از کاربر دوم"))

    assert [item["text"] for item in sent] == replies
    assert [item["chat_id"] for item in sent] == [501, 501, 502]

    # The second OpenRouter request proves history was restored from SQLite.
    assert bodies[1]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "سلام"},
        {"role": "assistant", "content": replies[0]},
        {"role": "user", "content": "خریدارم، گوشی می‌خواهم"},
    ]
    # A different user never sees user 501's history.
    assert bodies[2]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "سلام از کاربر دوم"},
    ]

    # Inspect the database after the second run has shut down.
    db = Database(db_path)
    await db.connect()
    try:
        users = UserRepository(db)
        history = SQLiteHistoryStore(db)
        profile = await users.get(501)
        assert profile is not None
        assert profile.username == "sara"
        assert profile.first_name == "سارا"
        assert await users.get(502) is not None
        assert await history.recent_messages(501, max_turns=10) == [
            {"role": "user", "content": "سلام"},
            {"role": "assistant", "content": replies[0]},
            {"role": "user", "content": "خریدارم، گوشی می‌خواهم"},
            {"role": "assistant", "content": replies[1]},
        ]
        assert await history.recent_messages(502, max_turns=10) == [
            {"role": "user", "content": "سلام از کاربر دوم"},
            {"role": "assistant", "content": replies[2]},
        ]
    finally:
        await db.close()


async def test_profile_is_saved_for_start_command_without_creating_history(tmp_path: Path):
    db_path = tmp_path / "kalayab.db"
    sent: list[dict[str, Any]] = []
    bodies: list[dict[str, Any]] = []

    async with Stack(db_path, sent=sent, bodies=bodies, replies=["unused"]) as stack:
        assert stack.handler is not None
        await stack.handler(message_update(1, 700, "/start", username="ali", first_name="علی"))

    assert sent == [{"chat_id": 700, "text": WELCOME_TEXT}]
    assert bodies == []

    db = Database(db_path)
    await db.connect()
    try:
        profile = await UserRepository(db).get(700)
        assert profile is not None
        assert profile.username == "ali"
        assert profile.first_name == "علی"
        assert await SQLiteHistoryStore(db).recent_messages(700, max_turns=5) == []
    finally:
        await db.close()


async def test_failed_ai_call_is_not_saved_to_history(tmp_path: Path):
    db_path = tmp_path / "kalayab.db"
    sent: list[dict[str, Any]] = []
    bodies: list[dict[str, Any]] = []

    async with Stack(
        db_path, sent=sent, bodies=bodies, replies=[], fail_openrouter=True
    ) as stack:
        assert stack.handler is not None
        await stack.handler(message_update(1, 800, "سلام"))

    assert sent == [{"chat_id": 800, "text": AI_UNAVAILABLE_TEXT}]

    db = Database(db_path)
    await db.connect()
    try:
        # Profile is still stored, but the failed turn must not be in history.
        assert await UserRepository(db).get(800) is not None
        assert await SQLiteHistoryStore(db).recent_messages(800, max_turns=5) == []
        rows = await db.fetch_all("SELECT COUNT(*) AS count FROM conversations")
        assert rows[0]["count"] == 0
    finally:
        await db.close()
