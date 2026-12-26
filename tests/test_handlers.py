from __future__ import annotations

from typing import Any

import pytest

from app.agent.core import (
    AgentResponseError,
    AgentTimeoutError,
    AgentUnavailableError,
)
from app.bot.handlers import (
    AI_UNAVAILABLE_TEXT,
    HELP_TEXT,
    NON_TEXT_TEXT,
    WELCOME_TEXT,
    BotHandler,
)
from app.database.db import DatabaseError


class FakeBot:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_message(
        self,
        chat_id: int | str,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> Any:
        self.sent.append(
            {
                "chat_id": chat_id,
                "text": text,
                "reply_to_message_id": reply_to_message_id,
                "reply_markup": reply_markup,
            }
        )
        return {"message_id": len(self.sent)}


class FakeAgent:
    def __init__(self, reply_text: str = "پاسخ آزمایشی", error: Exception | None = None) -> None:
        self.reply_text = reply_text
        self.error = error
        self.calls: list[tuple[int, str]] = []

    async def reply(self, user_id: int, text: str) -> str:
        self.calls.append((user_id, text))
        if self.error is not None:
            raise self.error
        return self.reply_text


class FakeProfiles:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.users: list[dict[str, Any]] = []

    async def upsert_from_bale(self, user: dict[str, Any]) -> None:
        self.users.append(dict(user))
        if self.error is not None:
            raise self.error


def message_update(
    text: Any = "سلام",
    *,
    user_id: int = 1001,
    chat_id: int | None = None,
    chat_type: str = "private",
    is_bot: bool = False,
) -> dict[str, Any]:
    if chat_id is None:
        chat_id = user_id
    message: dict[str, Any] = {
        "message_id": 1,
        "from": {"id": user_id, "is_bot": is_bot, "first_name": "کاربر"},
        "chat": {"id": chat_id, "type": chat_type},
    }
    if text is not None:
        message["text"] = text
    return {"update_id": 1, "message": message}


async def test_start_sends_persian_welcome_without_calling_agent():
    bot = FakeBot()
    agent = FakeAgent()
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update("/start", chat_id=555))

    assert len(bot.sent) == 1
    assert bot.sent[0]["chat_id"] == 555
    assert bot.sent[0]["text"] == WELCOME_TEXT
    assert "کالیاب" in WELCOME_TEXT
    assert "خریدار" in WELCOME_TEXT and "فروشنده" in WELCOME_TEXT
    assert agent.calls == []


async def test_start_with_bot_username_sends_welcome_and_help_sends_help():
    bot = FakeBot()
    agent = FakeAgent()
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update("/start@kalayab_bot"))
    await handler(message_update("/help"))
    await handler(message_update("  /HELP  "))

    assert [item["text"] for item in bot.sent] == [WELCOME_TEXT, HELP_TEXT, HELP_TEXT]
    assert agent.calls == []


async def test_regular_text_is_delegated_to_agent_and_reply_is_sent():
    bot = FakeBot()
    agent = FakeAgent(reply_text="سلام! خریدار هستید یا فروشنده؟")
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update("  دنبال یک گوشی سامسونگ هستم  ", user_id=1001, chat_id=555))

    assert agent.calls == [(1001, "دنبال یک گوشی سامسونگ هستم")]
    assert bot.sent == [
        {
            "chat_id": 555,
            "text": "سلام! خریدار هستید یا فروشنده؟",
            "reply_to_message_id": None,
            "reply_markup": None,
        }
    ]


async def test_unknown_slash_text_is_treated_as_normal_text():
    bot = FakeBot()
    agent = FakeAgent(reply_text="پاسخ")
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update("/startx"))

    assert agent.calls == [(1001, "/startx")]
    assert bot.sent[0]["text"] == "پاسخ"


@pytest.mark.parametrize(
    "error",
    [
        AgentTimeoutError("timed out"),
        AgentUnavailableError("OpenRouter returned HTTP 500", status_code=500),
        AgentResponseError("empty reply"),
    ],
)
async def test_agent_failures_send_persian_fallback_instead_of_crashing(error: Exception):
    bot = FakeBot()
    agent = FakeAgent(error=error)
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update("سلام"))

    assert agent.calls == [(1001, "سلام")]
    assert bot.sent[0]["text"] == AI_UNAVAILABLE_TEXT
    assert "هوش" not in AI_UNAVAILABLE_TEXT  # user-facing message stays simple
    assert "پاسخ" in AI_UNAVAILABLE_TEXT


async def test_non_text_message_gets_non_text_reply_without_calling_agent():
    bot = FakeBot()
    agent = FakeAgent()
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update(None))
    await handler(message_update("   "))

    assert [item["text"] for item in bot.sent] == [NON_TEXT_TEXT, NON_TEXT_TEXT]
    assert agent.calls == []


async def test_bot_senders_are_ignored():
    bot = FakeBot()
    agent = FakeAgent()
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update("hello", is_bot=True))

    assert bot.sent == []
    assert agent.calls == []


async def test_group_and_channel_messages_are_ignored():
    bot = FakeBot()
    agent = FakeAgent()
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update("hello", chat_type="group", chat_id=-100))
    await handler(message_update("hello", chat_type="channel", chat_id=-200))

    assert bot.sent == []
    assert agent.calls == []


async def test_non_message_updates_are_ignored():
    bot = FakeBot()
    agent = FakeAgent()
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler({"update_id": 2, "callback_query": {"id": "cb", "data": "x"}})
    await handler({"update_id": 3})
    await handler({})

    assert bot.sent == []
    assert agent.calls == []


async def test_malformed_messages_are_ignored():
    bot = FakeBot()
    agent = FakeAgent()
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler({"update_id": 4, "message": {"text": "hi"}})
    await handler({"update_id": 5, "message": {"text": "hi", "from": {"id": "x"}, "chat": {"id": 1}}})
    await handler({"update_id": 6, "message": {"text": "hi", "from": {"id": -5}, "chat": {"id": -5}}})
    await handler({"update_id": 7, "message": {"text": "hi", "from": {"id": True}, "chat": {"id": 1}}})

    assert bot.sent == []
    assert agent.calls == []


async def test_profile_is_upserted_for_commands_and_text_messages():
    bot = FakeBot()
    agent = FakeAgent()
    profiles = FakeProfiles()
    handler = BotHandler(bot, agent, profiles)

    await handler(message_update("/start", user_id=50))
    await handler(message_update("سلام", user_id=50))

    assert [user["id"] for user in profiles.users] == [50, 50]
    assert profiles.users[0]["first_name"] == "کاربر"
    assert [item["text"] for item in bot.sent] == [WELCOME_TEXT, agent.reply_text]


async def test_profile_store_failure_does_not_block_replies():
    bot = FakeBot()
    agent = FakeAgent(reply_text="پاسخ")
    profiles = FakeProfiles(error=DatabaseError("db down"))
    handler = BotHandler(bot, agent, profiles)

    await handler(message_update("/start"))
    await handler(message_update("سلام"))

    assert [item["text"] for item in bot.sent] == [WELCOME_TEXT, "پاسخ"]
    assert agent.calls == [(1001, "سلام")]


async def test_ignored_messages_do_not_touch_profiles():
    bot = FakeBot()
    agent = FakeAgent()
    profiles = FakeProfiles()
    handler = BotHandler(bot, agent, profiles)

    await handler(message_update("hello", is_bot=True))
    await handler(message_update("hello", chat_type="group", chat_id=-100))
    await handler({"update_id": 1, "callback_query": {"id": "x"}})

    assert profiles.users == []
    assert bot.sent == []
    assert agent.calls == []


async def test_two_users_are_delegated_with_their_own_ids_and_chats():
    bot = FakeBot()
    agent = FakeAgent(reply_text="پاسخ")
    handler = BotHandler(bot, agent, FakeProfiles())

    await handler(message_update("/start", user_id=111, chat_id=111))
    await handler(message_update("سلام", user_id=222, chat_id=222))
    await handler(message_update("گوشی می‌خواهم", user_id=111, chat_id=111))

    assert agent.calls == [(222, "سلام"), (111, "گوشی می‌خواهم")]
    assert [(item["chat_id"], item["text"]) for item in bot.sent] == [
        (111, WELCOME_TEXT),
        (222, "پاسخ"),
        (111, "پاسخ"),
    ]
