from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.bot.client import BaleAPIError, BaleConnectionError
from app.bot.polling import poll_updates


class ScriptedBot:
    """Returns scripted getUpdates results and stops the loop when exhausted."""

    def __init__(self, responses: list[Any], stop_event: asyncio.Event) -> None:
        self._responses = list(responses)
        self._stop_event = stop_event
        self.calls: list[dict[str, Any]] = []

    async def get_updates(
        self,
        *,
        offset: int | None = None,
        limit: int = 100,
        timeout: int | None = None,
    ) -> list[dict[str, Any]]:
        self.calls.append({"offset": offset, "limit": limit, "timeout": timeout})
        if not self._responses:
            self._stop_event.set()
            return []
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


async def test_updates_are_dispatched_and_offset_advances():
    stop = asyncio.Event()
    updates = [{"update_id": 10}, {"update_id": 11}]
    bot = ScriptedBot([updates], stop)
    received: list[int] = []

    async def handler(update: dict[str, Any]) -> None:
        received.append(update["update_id"])

    await asyncio.wait_for(poll_updates(bot, handler, stop_event=stop), timeout=2)

    assert sorted(received) == [10, 11]
    assert [call["offset"] for call in bot.calls] == [None, 12]


async def test_handler_errors_do_not_stop_polling():
    stop = asyncio.Event()
    bot = ScriptedBot([[{"update_id": 1}], [{"update_id": 2}]], stop)
    seen: list[int] = []

    async def handler(update: dict[str, Any]) -> None:
        seen.append(update["update_id"])
        raise RuntimeError("boom")

    await asyncio.wait_for(poll_updates(bot, handler, stop_event=stop), timeout=2)

    assert seen == [1, 2]
    assert len(bot.calls) == 3


async def test_transient_errors_are_retried_with_backoff():
    stop = asyncio.Event()
    bot = ScriptedBot(
        [
            BaleConnectionError("network down"),
            BaleAPIError("getUpdates", 500, "Internal Server Error"),
            [{"update_id": 5}],
        ],
        stop,
    )
    seen: list[int] = []

    async def handler(update: dict[str, Any]) -> None:
        seen.append(update["update_id"])

    poll_task = asyncio.create_task(
        poll_updates(
            bot,
            handler,
            stop_event=stop,
            backoff_initial=0.005,
            backoff_max=0.02,
        )
    )
    await asyncio.wait_for(poll_task, timeout=2)

    assert seen == [5]
    assert [call["offset"] for call in bot.calls] == [None, None, None, 6]


async def test_rate_limit_and_conflict_errors_are_retried():
    stop = asyncio.Event()
    bot = ScriptedBot(
        [
            BaleAPIError("getUpdates", 409, "Conflict"),
            BaleAPIError("getUpdates", 429, "Too Many Requests"),
            [{"update_id": 1}],
        ],
        stop,
    )
    received: list[int] = []

    async def handler(update: dict[str, Any]) -> None:
        received.append(update["update_id"])

    await asyncio.wait_for(
        poll_updates(bot, handler, stop_event=stop, backoff_initial=0.001, backoff_max=0.002),
        timeout=2,
    )

    assert received == [1]
    assert len(bot.calls) == 4


@pytest.mark.parametrize("error_code", [401, 403, 404])
async def test_auth_errors_are_fatal(error_code: int):
    stop = asyncio.Event()
    bot = ScriptedBot([BaleAPIError("getUpdates", error_code, "Auth failure")], stop)

    async def handler(update: dict[str, Any]) -> None:  # pragma: no cover - never called
        raise AssertionError("handler must not be called")

    with pytest.raises(BaleAPIError) as exc_info:
        await asyncio.wait_for(poll_updates(bot, handler, stop_event=stop), timeout=2)
    assert exc_info.value.error_code == error_code
    assert len(bot.calls) == 1


async def test_updates_for_different_users_are_processed_concurrently():
    stop = asyncio.Event()
    bot = ScriptedBot([[{"update_id": 1}, {"update_id": 2}]], stop)
    both_started = asyncio.Event()
    release = asyncio.Event()
    started: list[int] = []

    async def handler(update: dict[str, Any]) -> None:
        started.append(update["update_id"])
        if len(started) == 2:
            both_started.set()
        await release.wait()

    poll_task = asyncio.create_task(poll_updates(bot, handler, stop_event=stop))
    await asyncio.wait_for(both_started.wait(), timeout=2)
    assert sorted(started) == [1, 2]
    release.set()
    await asyncio.wait_for(poll_task, timeout=2)


async def test_stop_event_stops_waiting_and_pending_tasks_are_cancelled():
    stop = asyncio.Event()
    bot = ScriptedBot([[{"update_id": 1}]], stop)
    never = asyncio.Event()

    async def handler(update: dict[str, Any]) -> None:
        await never.wait()

    poll_task = asyncio.create_task(
        poll_updates(bot, handler, stop_event=stop, backoff_initial=0.001)
    )
    await asyncio.sleep(0)
    stop.set()
    # The pending handler waits up to 10s in the background; cancelling the
    # poll task must still shut everything down promptly.
    poll_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(poll_task, timeout=1)
