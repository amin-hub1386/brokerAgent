"""Async SQLite connection management and schema for Kalayab.

One :class:`Database` instance owns a single long-lived ``aiosqlite``
connection. All operations go through an ``asyncio.Lock`` so concurrent
handlers cannot interleave statements inside the same transaction.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiosqlite

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    username TEXT,
    first_name TEXT,
    last_name TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conversations_user_id
    ON conversations (user_id, id);
"""


class DatabaseError(RuntimeError):
    """Raised when SQLite cannot complete an operation.

    Error messages contain no user data and are safe to log.
    """


class Database:
    """Thin async wrapper around a single SQLite connection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        """Open the database file and create tables if needed (idempotent)."""

        if self._conn is not None:
            return

        conn: aiosqlite.Connection | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(str(self.path), timeout=10.0)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA foreign_keys = ON")
            await conn.execute("PRAGMA journal_mode = WAL")
            await conn.execute("PRAGMA busy_timeout = 5000")
            await conn.executescript(SCHEMA)
            await conn.commit()
        except (sqlite3.Error, OSError) as exc:
            if conn is not None:
                try:
                    await conn.close()
                except Exception:  # pragma: no cover - defensive
                    pass
            logger.error("Could not initialise the database: %s", type(exc).__name__)
            raise DatabaseError("Could not initialise the database") from exc
        self._conn = conn

    async def close(self) -> None:
        """Close the connection (safe to call even if never connected)."""

        async with self._lock:
            conn, self._conn = self._conn, None
            if conn is not None:
                try:
                    await conn.close()
                except sqlite3.Error as exc:  # pragma: no cover - defensive
                    logger.warning("Error while closing database: %s", type(exc).__name__)

    def _require_connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise DatabaseError("Database is not connected")
        return self._conn

    @staticmethod
    async def _rollback_quietly(conn: aiosqlite.Connection) -> None:
        try:
            await conn.rollback()
        except Exception:  # pragma: no cover - defensive
            pass

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        """Run a writing statement in its own transaction; return lastrowid."""

        async with self._lock:
            conn = self._require_connection()
            try:
                cursor = await conn.execute(sql, params)
                try:
                    lastrowid = cursor.lastrowid
                finally:
                    await cursor.close()
                await conn.commit()
                return int(lastrowid or 0)
            except sqlite3.Error as exc:
                await self._rollback_quietly(conn)
                logger.error("Database write failed: %s", type(exc).__name__)
                raise DatabaseError("Database write failed") from exc

    async def fetch_one(
        self, sql: str, params: Sequence[Any] = ()
    ) -> aiosqlite.Row | None:
        async with self._lock:
            conn = self._require_connection()
            try:
                cursor = await conn.execute(sql, params)
                try:
                    return await cursor.fetchone()
                finally:
                    await cursor.close()
            except sqlite3.Error as exc:
                logger.error("Database read failed: %s", type(exc).__name__)
                raise DatabaseError("Database read failed") from exc

    async def fetch_all(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[aiosqlite.Row]:
        async with self._lock:
            conn = self._require_connection()
            try:
                cursor = await conn.execute(sql, params)
                try:
                    return list(await cursor.fetchall())
                finally:
                    await cursor.close()
            except sqlite3.Error as exc:
                logger.error("Database read failed: %s", type(exc).__name__)
                raise DatabaseError("Database read failed") from exc

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield the connection inside a lock-protected transaction."""

        async with self._lock:
            conn = self._require_connection()
            try:
                yield conn
                await conn.commit()
            except sqlite3.Error as exc:
                await self._rollback_quietly(conn)
                logger.error("Database transaction failed: %s", type(exc).__name__)
                raise DatabaseError("Database transaction failed") from exc
            except BaseException:
                await self._rollback_quietly(conn)
                raise
