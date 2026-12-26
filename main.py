"""Kalayab entry point: connect to Bale and process updates via long polling."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

from app.agent.core import ConversationAgent, OpenRouterClient
from app.bot.client import BaleBot, BaleError
from app.bot.handlers import BotHandler
from app.bot.polling import poll_updates
from app.config import ConfigError, Settings, load_settings
from app.database.db import Database, DatabaseError
from app.database.history import SQLiteHistoryStore
from app.database.users import UserRepository
from app.logging_config import configure_logging

logger = logging.getLogger("kalayab")


async def run(settings: Settings) -> None:
    bot = BaleBot.from_settings(settings)
    ai_client = OpenRouterClient.from_settings(settings)
    db = Database(settings.database_path)
    try:
        await db.connect()
        users = UserRepository(db)
        history = SQLiteHistoryStore(db)
        agent = ConversationAgent(ai_client, history=history)
        logger.info("Database ready: %s", db.path.name)

        me = await bot.get_me()
        bot_name = me.get("username") or me.get("first_name") or "bot"
        logger.info("Connected to Bale as %s (id=%s)", bot_name, me.get("id"))
        logger.info("OpenRouter model configured: %s", settings.openrouter_model)
        logger.info("Kalayab is running; press Ctrl+C to stop.")

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_event.set)
            except (NotImplementedError, RuntimeError, ValueError):
                # Windows' default event loop does not support signal handlers.
                pass

        await poll_updates(bot, BotHandler(bot, agent, users), stop_event=stop_event)
    finally:
        await ai_client.aclose()
        await bot.aclose()
        await db.close()


def main() -> int:
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    configure_logging(settings.log_level)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        logger.info("Kalayab stopped.")
    except BaleError as exc:
        logger.error("Bale connection failed: %s", exc)
        return 1
    except DatabaseError as exc:
        logger.error("Database error: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
