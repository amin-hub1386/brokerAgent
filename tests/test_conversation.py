"""Stage 3 tests: per-user conversation agent, system prompt and memory."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.agent.core import (
    AgentTimeoutError,
    AgentUnavailableError,
    ConversationAgent,
    InMemoryHistory,
)
from app.agent.prompts import SYSTEM_PROMPT


class ScriptedClient:
    """Fake OpenRouterClient.complete that records every request."""

    def __init__(self, replies: list[str] | None = None) -> None:
        self._replies = list(replies or ["پاسخ"])
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: Any,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]


class FlakyClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[list[dict[str, str]]] = []

    async def complete(
        self,
        messages: Any,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append([dict(message) for message in messages])
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_agent(client: Any, **kwargs: Any) -> tuple[ConversationAgent, InMemoryHistory]:
    history = kwargs.pop("history", None)
    if history is None:
        history = InMemoryHistory()
    return ConversationAgent(client, history=history, **kwargs), history


def test_system_prompt_contains_required_persian_guardrails():
    for phrase in [
        "کالیاب",
        "فارسی روان",
        "خریدار",
        "فروشنده",
        "بودجه",
        "مشخصات فنی",
        "قیمت",
        "موجودی",
        "تماس",
        "جستجوی وب",
        "هرگز",
        "خلاصه",
    ]:
        assert phrase in SYSTEM_PROMPT, phrase


async def test_first_reply_sends_system_prompt_plus_user_message():
    client = ScriptedClient(["سلام! چطور کمکتان کنم؟"])
    agent, history = make_agent(client)

    reply = await agent.reply(1001, "  سلام  ")

    assert reply == "سلام! چطور کمکتان کنم؟"
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "سلام"},
    ]
    assert call["temperature"] == 0.5
    assert call["max_tokens"] == 700
    assert history.messages_for(1001) == [
        {"role": "user", "content": "سلام"},
        {"role": "assistant", "content": "سلام! چطور کمکتان کنم؟"},
    ]


async def test_history_is_sent_on_following_turns():
    client = ScriptedClient(["سلام! خریدار هستید یا فروشنده؟", "چه گوشی‌ای مد نظرتان است؟"])
    agent, _ = make_agent(client)

    await agent.reply(1, "سلام")
    await agent.reply(1, "خریدارم")

    second_messages = client.calls[1]["messages"]
    assert second_messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "سلام"},
        {"role": "assistant", "content": "سلام! خریدار هستید یا فروشنده؟"},
        {"role": "user", "content": "خریدارم"},
    ]


async def test_histories_are_isolated_between_users():
    client = ScriptedClient(["a1", "a2", "b1"])
    agent, history = make_agent(client)

    await agent.reply(111, "پیام اول کاربر الف")
    await agent.reply(111, "پیام دوم کاربر الف")
    await agent.reply(222, "پیام کاربر ب")

    third_messages = client.calls[2]["messages"]
    assert third_messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "پیام کاربر ب"},
    ]
    assert all("کاربر الف" not in m["content"] for m in third_messages)
    assert [m["content"] for m in history.messages_for(111)] == [
        "پیام اول کاربر الف",
        "a1",
        "پیام دوم کاربر الف",
        "a2",
    ]
    assert [m["content"] for m in history.messages_for(222)] == ["پیام کاربر ب", "b1"]


async def test_only_recent_turns_are_sent_to_the_model():
    client = ScriptedClient(["r1", "r2", "r3", "r4"])
    agent, history = make_agent(client, max_history_turns=2)

    for text in ["u1", "u2", "u3", "u4"]:
        await agent.reply(1, text)

    # Before the 4th request only the previous two turns (u2/r2, u3/r3) are sent.
    fourth_messages = client.calls[3]["messages"]
    assert fourth_messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "r2"},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": "r3"},
        {"role": "user", "content": "u4"},
    ]
    # The history store itself keeps every message.
    assert [m["content"] for m in history.messages_for(1)] == ["u1", "r1", "u2", "r2", "u3", "r3", "u4", "r4"]


async def test_failed_model_call_does_not_pollute_history():
    client = FlakyClient(
        [
            AgentTimeoutError("timeout"),
            AgentUnavailableError("HTTP 500", status_code=500),
            "پاسخ موفق",
        ]
    )
    agent, history = make_agent(client)

    with pytest.raises(AgentTimeoutError):
        await agent.reply(1, "پیام ناموفق اول")
    assert history.messages_for(1) == []

    with pytest.raises(AgentUnavailableError):
        await agent.reply(1, "پیام ناموفق دوم")
    assert history.messages_for(1) == []

    assert await agent.reply(1, "پیام سوم") == "پاسخ موفق"
    # The successful request must not include the two failed messages.
    assert client.calls[2] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "پیام سوم"},
    ]
    assert [m["content"] for m in history.messages_for(1)] == ["پیام سوم", "پاسخ موفق"]


async def test_messages_from_same_user_are_serialized_in_order():
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    class BlockingFirstClient:
        def __init__(self) -> None:
            self.calls: list[list[dict[str, str]]] = []

        async def complete(self, messages: Any, *, temperature: Any = None, max_tokens: Any = None) -> str:
            call = [dict(message) for message in messages]
            self.calls.append(call)
            if len(self.calls) == 1:
                first_started.set()
                await release_first.wait()
                return "پاسخ اول"
            return "پاسخ دوم"

    client = BlockingFirstClient()
    agent, history = make_agent(client)

    first_task = asyncio.create_task(agent.reply(1, "پیام اول"))
    await asyncio.wait_for(first_started.wait(), timeout=2)

    second_task = asyncio.create_task(agent.reply(1, "پیام دوم"))
    for _ in range(5):
        await asyncio.sleep(0)
    # The second turn must wait for the first one instead of racing on history.
    assert len(client.calls) == 1

    release_first.set()
    assert await asyncio.wait_for(first_task, timeout=2) == "پاسخ اول"
    assert await asyncio.wait_for(second_task, timeout=2) == "پاسخ دوم"

    assert [m["content"] for m in client.calls[1]] == [
        SYSTEM_PROMPT,
        "پیام اول",
        "پاسخ اول",
        "پیام دوم",
    ]
    assert [m["content"] for m in history.messages_for(1)] == [
        "پیام اول",
        "پاسخ اول",
        "پیام دوم",
        "پاسخ دوم",
    ]


async def test_different_users_are_processed_concurrently():
    class BarrierClient:
        def __init__(self) -> None:
            self.started = 0
            self.both_started = asyncio.Event()

        async def complete(self, messages: Any, *, temperature: Any = None, max_tokens: Any = None) -> str:
            self.started += 1
            if self.started == 2:
                self.both_started.set()
            await asyncio.wait_for(self.both_started.wait(), timeout=2)
            return "ok"

    client = BarrierClient()
    agent, _ = make_agent(client)

    results = await asyncio.wait_for(
        asyncio.gather(agent.reply(1, "الف"), agent.reply(2, "ب")), timeout=3
    )
    assert results == ["ok", "ok"]
    assert client.started == 2


async def test_clear_history_resets_only_that_user():
    client = ScriptedClient(["a1", "b1", "a2"])
    agent, history = make_agent(client)

    await agent.reply(1, "الف")
    await agent.reply(2, "ب")
    await agent.clear_history(1)
    assert history.messages_for(1) == []
    assert len(history.messages_for(2)) == 2

    await agent.reply(1, "الف دوباره")
    last_messages = client.calls[2]["messages"]
    assert last_messages == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "الف دوباره"},
    ]


async def test_history_snapshot_is_a_copy():
    client = ScriptedClient(["پاسخ"])
    agent, history = make_agent(client)
    await agent.reply(1, "سلام")

    snapshot = history.messages_for(1)
    snapshot[0]["content"] = "تغییر داده شد"
    snapshot.append({"role": "user", "content": "جعلی"})

    assert history.messages_for(1) == [
        {"role": "user", "content": "سلام"},
        {"role": "assistant", "content": "پاسخ"},
    ]


async def test_history_store_failures_become_agent_errors():
    class BrokenHistory:
        def __init__(self, fail_on: str) -> None:
            self.fail_on = fail_on

        async def recent_messages(self, user_id: int, *, max_turns: int) -> list[dict[str, str]]:
            if self.fail_on == "load":
                raise RuntimeError("db down")
            return []

        async def add_exchange(self, user_id: int, user_text: str, assistant_text: str) -> None:
            if self.fail_on == "save":
                raise RuntimeError("db down")

        async def clear(self, user_id: int) -> None:
            raise RuntimeError("db down")

    load_agent = ConversationAgent(ScriptedClient(["x"]), history=BrokenHistory("load"))
    with pytest.raises(AgentUnavailableError):
        await load_agent.reply(1, "سلام")

    save_agent = ConversationAgent(ScriptedClient(["x"]), history=BrokenHistory("save"))
    with pytest.raises(AgentUnavailableError):
        await save_agent.reply(1, "سلام")

    with pytest.raises(AgentUnavailableError):
        await save_agent.clear_history(1)


async def test_invalid_inputs_are_rejected():
    agent, _ = make_agent(ScriptedClient())

    for bad_user_id in (0, -1, True, "1"):
        with pytest.raises(ValueError):
            await agent.reply(bad_user_id, "سلام")  # type: ignore[arg-type]
    for bad_text in ("", "   ", "\n\t"):
        with pytest.raises(ValueError):
            await agent.reply(1, bad_text)
    with pytest.raises(ValueError):
        ConversationAgent(ScriptedClient(), max_history_turns=0)
    with pytest.raises(ValueError):
        ConversationAgent(ScriptedClient(), max_history_turns=-3)
    with pytest.raises(ValueError):
        await agent.clear_history(0)


def test_repr_is_safe():
    agent, _ = make_agent(ScriptedClient())
    assert "secret" not in repr(agent).lower()
    assert "ConversationAgent" in repr(agent)
