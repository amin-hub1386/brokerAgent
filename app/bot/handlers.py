"""Bale update handling: commands, AI conversation, and friendly error replies."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Protocol

from app.agent.core import AgentError
from app.database.db import DatabaseError

logger = logging.getLogger(__name__)

WELCOME_TEXT = (
    "سلام! 👋 من «کالیاب» هستم؛ دستیار هوشمند خرید و فروش کالاهای دیجیتال.\n"
    "بگویید خریدار هستید یا فروشنده و چه کالایی مد نظرتان است تا کمکتان کنم."
)
HELP_TEXT = (
    "من «کالیاب» هستم و می‌توانم در خرید یا فروش کالاهای دیجیتال همراهتان باشم.\n"
    "کافی است نیازتان را ساده و طبیعی بنویسید؛ سؤال‌های لازم را یکی‌یکی می‌پرسم و "
    "در پایان خلاصه‌ای از نیازتان را مرور می‌کنیم."
)
NON_TEXT_TEXT = "فعلاً فقط پیام‌های متنی را می‌توانم پردازش کنم."
AI_UNAVAILABLE_TEXT = "متأسفانه الان نتوانستم پاسخ بدهم. لطفاً چند لحظه بعد دوباره امتحان کنید."

_COMMANDS = {"/start": WELCOME_TEXT, "/help": HELP_TEXT}


class MessageSender(Protocol):
    async def send_message(
        self,
        chat_id: int | str,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> Any: ...


class ConversationalAgent(Protocol):
    async def reply(self, user_id: int, text: str) -> str: ...


class ProfileStore(Protocol):
    async def upsert_from_bale(self, user: Mapping[str, Any]) -> Any: ...


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class BotHandler:
    """Turns incoming Bale updates into replies for a single user chat."""

    def __init__(
        self,
        bot: MessageSender,
        agent: ConversationalAgent,
        profiles: ProfileStore,
    ) -> None:
        self._bot = bot
        self._agent = agent
        self._profiles = profiles

    async def __call__(self, update: dict[str, Any]) -> None:
        message = update.get("message")
        if not isinstance(message, dict):
            # Stage 3 handles plain messages only (no callbacks/edits yet).
            return
        await self.handle_message(message)

    async def handle_message(self, message: dict[str, Any]) -> None:
        sender = message.get("from")
        chat = message.get("chat")
        if not isinstance(sender, dict) or not isinstance(chat, dict):
            return
        if sender.get("is_bot") is True:
            return

        chat_id = chat.get("id")
        user_id = sender.get("id")
        if not _is_int(chat_id) or not _is_int(user_id) or user_id <= 0:
            return
        if chat.get("type") not in (None, "private"):
            # Kalayab is a one-to-one assistant; group messages are ignored.
            return

        try:
            await self._profiles.upsert_from_bale(sender)
        except DatabaseError as exc:
            logger.warning("Could not save profile for user %s: %s", user_id, type(exc).__name__)

        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            await self._bot.send_message(chat_id, NON_TEXT_TEXT)
            return

        cleaned = text.strip()
        command = cleaned.split(maxsplit=1)[0].split("@", 1)[0].lower()
        if command in _COMMANDS:
            logger.info("User %s sent command %s", user_id, command)
            await self._bot.send_message(chat_id, _COMMANDS[command])
            return

        try:
            reply = await self._agent.reply(user_id, cleaned)
        except AgentError as exc:
            logger.warning("AI reply failed for user %s: %s", user_id, exc)
            reply = AI_UNAVAILABLE_TEXT

        logger.info("Replied to user %s", user_id)
        await self._bot.send_message(chat_id, reply)
