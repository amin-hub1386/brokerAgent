"""User profile persistence keyed by the Bale user ID."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.database.db import Database
from app.utils import utc_now_iso

logger = logging.getLogger(__name__)

_PROFILE_TEXT_MAX_LENGTH = 128


@dataclass(frozen=True)
class UserProfile:
    user_id: int
    username: str | None
    first_name: str | None
    last_name: str | None
    created_at: str
    updated_at: str
    last_seen_at: str


def _validate_user_id(user_id: Any) -> int:
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("user_id must be a positive integer")
    return user_id


def _clean_optional_text(value: Any, *, max_length: int = _PROFILE_TEXT_MAX_LENGTH) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return cleaned[:max_length]


def _row_to_profile(row: Any) -> UserProfile:
    return UserProfile(
        user_id=row["user_id"],
        username=row["username"],
        first_name=row["first_name"],
        last_name=row["last_name"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        last_seen_at=row["last_seen_at"],
    )


class UserRepository:
    """Stores one isolated profile row per Bale user ID."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def upsert_from_bale(self, user: Mapping[str, Any]) -> UserProfile:
        """Create or refresh the profile from a Bale ``User`` object."""

        if not isinstance(user, Mapping):
            raise ValueError("user must be a mapping")
        user_id = _validate_user_id(user.get("id"))
        username = _clean_optional_text(user.get("username"))
        first_name = _clean_optional_text(user.get("first_name"))
        last_name = _clean_optional_text(user.get("last_name"))
        now = utc_now_iso()

        await self._db.execute(
            """
            INSERT INTO users (
                user_id, username, first_name, last_name,
                created_at, updated_at, last_seen_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                username = COALESCE(excluded.username, users.username),
                first_name = COALESCE(excluded.first_name, users.first_name),
                last_name = COALESCE(excluded.last_name, users.last_name),
                updated_at = excluded.updated_at,
                last_seen_at = excluded.last_seen_at
            """,
            (user_id, username, first_name, last_name, now, now, now),
        )
        profile = await self.get(user_id)
        assert profile is not None  # just inserted/updated
        return profile

    async def get(self, user_id: int) -> UserProfile | None:
        user_id = _validate_user_id(user_id)
        row = await self._db.fetch_one(
            "SELECT user_id, username, first_name, last_name, created_at, updated_at, last_seen_at "
            "FROM users WHERE user_id = ?",
            (user_id,),
        )
        if row is None:
            return None
        return _row_to_profile(row)
