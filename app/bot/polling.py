"""Long-polling loop that receives Bale updates and dispatches them concurrently."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from .client import BaleAPIError, BaleConnectionError, BaleError

logger = logging.getLogger(__name__)

UpdateHandler = Callable[[dict[str, Any]], Awaitable[None]]

# Error codes after which polling cannot recover on its own.
_FATAL_API_ERROR_CODES = frozenset({401, 403, 404})


class PollingClient(Protocol):
    async def get_updates(
        self,
        *,
        offset: int | None = None,
        limit: int = 100,
        timeout: int | None = None,
    ) -> list[dict[str, Any]]: ...


async def _process_update(handler: UpdateHandler, update: dict[str, Any]) -> None:
    update_id = update.get("update_id")
    try:
        await handler(update)
    except asyncio.CancelledError:
        raise
    except BaleError as exc:
        logger.warning("Reply failed for update %s: %s", update_id, exc)
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Unhandled error while processing update %s: %s", update_id, type(exc).__name__)


async def poll_updates(
    bot: PollingClient,
    handler: UpdateHandler,
    *,
    stop_event: asyncio.Event | None = None,
    limit: int = 100,
    backoff_initial: float = 1.0,
    backoff_max: float = 30.0,
) -> None:
    """Long-poll ``getUpdates`` until ``stop_event`` is set.

    Each update is handled in its own task so slow work (AI calls, database
    writes) for one user never blocks other users. ``offset`` is advanced as
    soon as an update is received. Transient errors are retried with
    exponential backoff; authentication-style errors are raised.
    """

    stop = stop_event or asyncio.Event()
    offset: int | None = None
    backoff = backoff_initial
    tasks: set[asyncio.Task[None]] = set()

    def _schedule(update: dict[str, Any]) -> None:
        task = asyncio.create_task(_process_update(handler, update))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    try:
        while not stop.is_set():
            try:
                updates = await bot.get_updates(offset=offset, limit=limit)
            except BaleAPIError as exc:
                if exc.error_code in _FATAL_API_ERROR_CODES:
                    raise
                logger.warning("Polling failed (%s); retrying in %.1fs", exc, backoff)
                await _wait_or_stop(stop, backoff)
                backoff = min(backoff * 2, backoff_max)
                continue
            except BaleConnectionError as exc:
                logger.warning("Polling failed (%s); retrying in %.1fs", exc, backoff)
                await _wait_or_stop(stop, backoff)
                backoff = min(backoff * 2, backoff_max)
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Unexpected polling error (%s); retrying in %.1fs", type(exc).__name__, backoff)
                await _wait_or_stop(stop, backoff)
                backoff = min(backoff * 2, backoff_max)
                continue

            backoff = backoff_initial
            for update in updates:
                if not isinstance(update, dict):
                    continue
                update_id = update.get("update_id")
                if isinstance(update_id, int) and not isinstance(update_id, bool):
                    candidate = update_id + 1
                    if offset is None or candidate > offset:
                        offset = candidate
                _schedule(update)
    finally:
        if tasks:
            # Give in-flight replies a short chance to finish on shutdown.
            _, pending = await asyncio.wait(set(tasks), timeout=10.0)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)


async def _wait_or_stop(stop: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass
