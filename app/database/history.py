"""Persistent per-user conversation history backed by SQLite."""

from __future__ import annotations

from app.database.db import Database
from app.utils import utc_now_iso


def _validate_user_id(user_id: object) -> int:
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("user_id must be a positive integer")
    return user_id


class SQLiteHistoryStore:
    """Stores every conversation turn for each user, isolated by ``user_id``."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def recent_messages(self, user_id: int, *, max_turns: int) -> list[dict[str, str]]:
        """Return the newest ``max_turns`` user/assistant pairs, oldest first."""

        user_id = _validate_user_id(user_id)
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        rows = await self._db.fetch_all(
            """
            SELECT role, content FROM (
                SELECT id, role, content
                FROM conversations
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
            """,
            (user_id, max_turns * 2),
        )
        return [{"role": row["role"], "content": row["content"]} for row in rows]

    async def add_exchange(self, user_id: int, user_text: str, assistant_text: str) -> None:
        """Persist one user message and its assistant reply atomically."""

        user_id = _validate_user_id(user_id)
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be a non-empty string")
        if not isinstance(assistant_text, str) or not assistant_text.strip():
            raise ValueError("assistant_text must be a non-empty string")
        now = utc_now_iso()
        async with self._db.transaction() as conn:
            await conn.execute(
                "INSERT INTO conversations (user_id, role, content, created_at) "
                "VALUES (?, 'user', ?, ?)",
                (user_id, user_text, now),
            )
            await conn.execute(
                "INSERT INTO conversations (user_id, role, content, created_at) "
                "VALUES (?, 'assistant', ?, ?)",
                (user_id, assistant_text, now),
            )

    async def clear(self, user_id: int) -> None:
        user_id = _validate_user_id(user_id)
        await self._db.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
