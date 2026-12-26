"""Asynchronous Bale Bot API client.

Bale's Bot API is Telegram-compatible: every request is an HTTPS POST to
``https://tapi.bale.ai/bot<token>/<method>`` and answers with a JSON object
containing ``ok`` and ``result`` (see https://docs.bale.ai). Only the methods
used by this project are wrapped here.

The bot token is part of the request URL, so it must never appear in logs or
error messages; every failure raised from this module carries only the method
name and the sanitized API description.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

_READ_TIMEOUT_MARGIN_SECONDS = 10.0


class BaleError(RuntimeError):
    """Base class for Bale Bot API failures."""


class BaleConnectionError(BaleError):
    """The Bale API could not be reached or returned an unusable response."""


class BaleAPIError(BaleError):
    """The Bale API rejected a request (``ok=false``)."""

    def __init__(self, method: str, error_code: int | None, description: str | None) -> None:
        self.method = method
        self.error_code = error_code
        self.description = description
        code = f" (error_code={error_code})" if error_code is not None else ""
        detail = f": {description}" if description else ""
        super().__init__(f"Bale API {method} failed{code}{detail}")


class BaleBot:
    """Minimal async wrapper around the Bale Bot API."""

    def __init__(
        self,
        token: str,
        *,
        base_url: str = "https://tapi.bale.ai",
        poll_timeout_seconds: int = 30,
        request_timeout_seconds: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not token or ":" not in token:
            raise ValueError("A valid Bale bot token is required")
        self._token = token
        self._base_url = base_url.rstrip("/")
        self._poll_timeout_seconds = poll_timeout_seconds
        self._request_timeout_seconds = request_timeout_seconds
        self._client = httpx.AsyncClient(
            timeout=request_timeout_seconds,
            transport=transport,
            headers={"User-Agent": "KalayabBot/0.1"},
            follow_redirects=False,
        )

    @classmethod
    def from_settings(cls, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> BaleBot:
        return cls(
            settings.bale_bot_token,
            base_url=settings.bale_api_base_url,
            poll_timeout_seconds=settings.poll_timeout_seconds,
            request_timeout_seconds=settings.request_timeout_seconds,
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"BaleBot(base_url={self._base_url!r})"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self._base_url}/bot{self._token}/{method}"
        try:
            response = await self._client.post(
                url,
                json=params or {},
                timeout=timeout if timeout is not None else self._request_timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            logger.warning("Bale API %s timed out", method)
            raise BaleConnectionError(f"Bale API {method} timed out") from exc
        except httpx.HTTPError as exc:
            logger.warning("Bale API %s request failed: %s", method, type(exc).__name__)
            raise BaleConnectionError(f"Bale API {method} request failed") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            logger.warning("Bale API %s returned non-JSON (HTTP %s)", method, response.status_code)
            raise BaleConnectionError(f"Bale API {method} returned an invalid response") from exc
        if not isinstance(payload, dict):
            raise BaleConnectionError(f"Bale API {method} returned an invalid response")

        if not payload.get("ok"):
            raw_code = payload.get("error_code")
            error_code = raw_code if isinstance(raw_code, int) else response.status_code
            raw_description = payload.get("description")
            description = raw_description if isinstance(raw_description, str) and raw_description else None
            logger.warning(
                "Bale API %s failed: error_code=%s description=%s",
                method,
                error_code,
                description,
            )
            raise BaleAPIError(method, error_code, description)

        return payload.get("result")

    async def get_me(self) -> dict[str, Any]:
        result = await self._call("getMe")
        if not isinstance(result, dict):
            raise BaleConnectionError("Bale API getMe returned an invalid response")
        return result

    async def get_updates(
        self,
        *,
        offset: int | None = None,
        limit: int = 100,
        timeout: int | None = None,
    ) -> list[dict[str, Any]]:
        poll_timeout = self._poll_timeout_seconds if timeout is None else timeout
        params: dict[str, Any] = {"limit": limit, "timeout": poll_timeout}
        if offset is not None:
            params["offset"] = offset

        result = await self._call(
            "getUpdates",
            params,
            timeout=poll_timeout + _READ_TIMEOUT_MARGIN_SECONDS,
        )
        if not isinstance(result, list):
            raise BaleConnectionError("Bale API getUpdates returned an invalid response")
        return [item for item in result if isinstance(item, dict)]

    async def send_message(
        self,
        chat_id: int | str,
        text: str,
        *,
        reply_to_message_id: int | None = None,
        reply_markup: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            params["reply_to_message_id"] = reply_to_message_id
        if reply_markup is not None:
            params["reply_markup"] = reply_markup

        result = await self._call("sendMessage", params)
        if not isinstance(result, dict):
            raise BaleConnectionError("Bale API sendMessage returned an invalid response")
        return result
