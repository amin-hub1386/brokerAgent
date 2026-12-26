"""Stage 4 tests: SQLite database, user profiles and persistent history."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from app.database.db import Database, DatabaseError
from app.database.history import SQLiteHistoryStore
from app.database.users import UserRepository


@pytest.fixture
async def db(tmp_path: Path):
    database = Database(tmp_path / "nested" / "kalayab.db")
    await database.connect()
    try:
        yield database
    finally:
        await database.close()


async def test_connect_creates_file_and_is_idempotent(tmp_path: Path):
    path = tmp_path / "a" / "b" / "kalayab.db"
    database = Database(path)
    await database.connect()
    await database.connect()  # second call is a no-op
    try:
        assert path.exists()
        rows = await database.fetch_all(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        assert [row["name"] for row in rows] == ["conversations", "users"]
    finally:
        await database.close()
        await database.close()  # closing twice is harmless


async def test_operations_fail_cleanly_before_connect(tmp_path: Path):
    database = Database(tmp_path / "never.db")
    with pytest.raises(DatabaseError):
        await database.fetch_all("SELECT 1")
    with pytest.raises(DatabaseError):
        await database.execute("SELECT 1")
    await database.close()  # safe


async def test_bad_sql_is_reported_as_database_error(db: Database):
    with pytest.raises(DatabaseError):
        await db.execute("INSERT INTO missing_table VALUES (1)")
    with pytest.raises(DatabaseError):
        await db.fetch_all("SELECT * FROM missing_table")


async def test_upsert_profile_creates_and_updates_preserving_created_at(db: Database):
    users = UserRepository(db)

    profile = await users.upsert_from_bale(
        {"id": 1001, "username": "ali", "first_name": "علی", "last_name": "رضایی"}
    )
    assert profile.user_id == 1001
    assert profile.username == "ali"
    assert profile.first_name == "علی"
    assert profile.last_name == "رضایی"
    assert profile.created_at == profile.updated_at == profile.last_seen_at
    datetime.fromisoformat(profile.created_at)  # valid ISO-8601

    await asyncio.sleep(0.01)
    updated = await users.upsert_from_bale({"id": 1001, "first_name": "علی جدید"})

    assert updated.created_at == profile.created_at
    assert updated.updated_at > profile.updated_at
    assert updated.last_seen_at == updated.updated_at
    # Missing fields in the new payload must not erase stored values.
    assert updated.username == "ali"
    assert updated.first_name == "علی جدید"
    assert updated.last_name == "رضایی"
    assert await users.get(1001) == updated
    assert await users.get(9999) is None


async def test_profiles_are_isolated_per_user(db: Database):
    users = UserRepository(db)
    await users.upsert_from_bale({"id": 1, "username": "user_one", "first_name": "اول"})
    await users.upsert_from_bale({"id": 2, "username": "user_two", "first_name": "دوم"})
    await users.upsert_from_bale({"id": 1, "first_name": "اول تغییر کرد"})

    first = await users.get(1)
    second = await users.get(2)
    assert first is not None and second is not None
    assert first.first_name == "اول تغییر کرد"
    assert first.username == "user_one"
    assert second.first_name == "دوم"
    assert second.username == "user_two"


@pytest.mark.parametrize("bad_id", [0, -1, True, False, "1", None, 1.5])
async def test_upsert_rejects_invalid_user_ids(db: Database, bad_id: Any):
    users = UserRepository(db)
    with pytest.raises(ValueError):
        await users.upsert_from_bale({"id": bad_id, "first_name": "x"})
    with pytest.raises(ValueError):
        await users.get(bad_id)


async def test_upsert_rejects_non_mapping(db: Database):
    users = UserRepository(db)
    with pytest.raises(ValueError):
        await users.upsert_from_bale("not-a-mapping")  # type: ignore[arg-type]


async def test_profile_text_fields_are_sanitized(db: Database):
    users = UserRepository(db)
    profile = await users.upsert_from_bale(
        {
            "id": 5,
            "username": "  " + "u" * 300 + "  ",
            "first_name": "   ",
            "last_name": 12345,
        }
    )
    assert profile.username == "u" * 128
    assert profile.first_name is None
    assert profile.last_name is None


async def test_history_add_and_recent_messages_order_and_limit(db: Database):
    users = UserRepository(db)
    await users.upsert_from_bale({"id": 10, "first_name": "کاربر"})
    history = SQLiteHistoryStore(db)

    for index in range(1, 4):
        await history.add_exchange(10, f"user-{index}", f"assistant-{index}")

    assert await history.recent_messages(10, max_turns=2) == [
        {"role": "user", "content": "user-2"},
        {"role": "assistant", "content": "assistant-2"},
        {"role": "user", "content": "user-3"},
        {"role": "assistant", "content": "assistant-3"},
    ]
    assert await history.recent_messages(10, max_turns=10) == [
        {"role": "user", "content": "user-1"},
        {"role": "assistant", "content": "assistant-1"},
        {"role": "user", "content": "user-2"},
        {"role": "assistant", "content": "assistant-2"},
        {"role": "user", "content": "user-3"},
        {"role": "assistant", "content": "assistant-3"},
    ]
    assert await history.recent_messages(999, max_turns=5) == []


async def test_history_is_isolated_and_clear_only_affects_one_user(db: Database):
    users = UserRepository(db)
    await users.upsert_from_bale({"id": 1})
    await users.upsert_from_bale({"id": 2})
    history = SQLiteHistoryStore(db)

    await history.add_exchange(1, "سلام از یک", "پاسخ به یک")
    await history.add_exchange(2, "سلام از دو", "پاسخ به دو")

    assert await history.recent_messages(1, max_turns=5) == [
        {"role": "user", "content": "سلام از یک"},
        {"role": "assistant", "content": "پاسخ به یک"},
    ]
    assert await history.recent_messages(2, max_turns=5) == [
        {"role": "user", "content": "سلام از دو"},
        {"role": "assistant", "content": "پاسخ به دو"},
    ]

    await history.clear(1)
    assert await history.recent_messages(1, max_turns=5) == []
    assert await history.recent_messages(2, max_turns=5) == [
        {"role": "user", "content": "سلام از دو"},
        {"role": "assistant", "content": "پاسخ به دو"},
    ]


async def test_history_for_unknown_user_fails_foreign_key_and_rolls_back(db: Database):
    history = SQLiteHistoryStore(db)
    with pytest.raises(DatabaseError):
        await history.add_exchange(777, "سلام", "پاسخ")

    rows = await db.fetch_all("SELECT COUNT(*) AS count FROM conversations")
    assert rows[0]["count"] == 0


@pytest.mark.parametrize("bad_user_id", [0, -1, True, "1", None])
async def test_history_rejects_invalid_user_ids(db: Database, bad_user_id: Any):
    history = SQLiteHistoryStore(db)
    with pytest.raises(ValueError):
        await history.recent_messages(bad_user_id, max_turns=3)
    with pytest.raises(ValueError):
        await history.add_exchange(bad_user_id, "x", "y")
    with pytest.raises(ValueError):
        await history.clear(bad_user_id)


async def test_history_validates_turns_and_message_text(db: Database):
    users = UserRepository(db)
    await users.upsert_from_bale({"id": 1})
    history = SQLiteHistoryStore(db)

    with pytest.raises(ValueError):
        await history.recent_messages(1, max_turns=0)
    with pytest.raises(ValueError):
        await history.add_exchange(1, "", "y")
    with pytest.raises(ValueError):
        await history.add_exchange(1, "x", "   ")
    with pytest.raises(ValueError):
        await history.add_exchange(1, 123, "y")  # type: ignore[arg-type]


async def test_data_survives_close_and_reconnect(tmp_path: Path):
    path = tmp_path / "kalayab.db"

    first = Database(path)
    await first.connect()
    users = UserRepository(first)
    history = SQLiteHistoryStore(first)
    profile = await users.upsert_from_bale(
        {"id": 501, "username": "sara", "first_name": "سارا"}
    )
    await history.add_exchange(501, "سلام", "سلام! چطور کمکتان کنم؟")
    await first.close()

    second = Database(path)
    await second.connect()
    try:
        users2 = UserRepository(second)
        history2 = SQLiteHistoryStore(second)
        assert await users2.get(501) == profile
        assert await history2.recent_messages(501, max_turns=5) == [
            {"role": "user", "content": "سلام"},
            {"role": "assistant", "content": "سلام! چطور کمکتان کنم؟"},
        ]

        await history2.add_exchange(501, "خریدارم", "چه محصولی می‌خواهید؟")
    finally:
        await second.close()

    third = Database(path)
    await third.connect()
    try:
        history3 = SQLiteHistoryStore(third)
        assert await history3.recent_messages(501, max_turns=5) == [
            {"role": "user", "content": "سلام"},
            {"role": "assistant", "content": "سلام! چطور کمکتان کنم؟"},
            {"role": "user", "content": "خریدارم"},
            {"role": "assistant", "content": "چه محصولی می‌خواهید؟"},
        ]
    finally:
        await third.close()


async def test_concurrent_writes_keep_each_users_data_separate(db: Database):
    users = UserRepository(db)
    user_ids = [1, 2, 3, 4, 5]
    await asyncio.gather(
        *(users.upsert_from_bale({"id": user_id, "first_name": f"کاربر {user_id}"}) for user_id in user_ids)
    )
    history = SQLiteHistoryStore(db)

    await asyncio.gather(
        *(
            history.add_exchange(user_id, f"u{user_id}-{turn}", f"a{user_id}-{turn}")
            for turn in range(5)
            for user_id in user_ids
        )
    )

    for user_id in user_ids:
        messages = await history.recent_messages(user_id, max_turns=10)
        assert len(messages) == 10
        for index, message in enumerate(messages):
            expected_role = "user" if index % 2 == 0 else "assistant"
            assert message["role"] == expected_role
            prefix = "u" if expected_role == "user" else "a"
            assert message["content"].startswith(f"{prefix}{user_id}-")
