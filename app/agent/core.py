"""AI agent core: OpenRouter integration via the OpenAI Python SDK.

OpenRouter exposes an OpenAI-compatible API at ``https://openrouter.ai/api/v1``.
All model calls go through :class:`OpenRouterClient`. Failures are converted to
small application-level exceptions whose messages never contain the API key.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import openai
from openai import AsyncOpenAI

from app.agent.prompts import SYSTEM_PROMPT
from app.config import Settings

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_TEMPERATURE = 0.4

DEFAULT_REPLY_TEMPERATURE = 0.5
DEFAULT_MAX_REPLY_TOKENS = 700
DEFAULT_MAX_HISTORY_TURNS = 10

Message = Mapping[str, str]


class AgentError(RuntimeError):
    """Base class for AI agent failures that the application can recover from."""


class AgentTimeoutError(AgentError):
    """The AI model did not answer in time."""


class AgentUnavailableError(AgentError):
    """The AI provider failed, rejected the request, or is unreachable."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class AgentResponseError(AgentError):
    """The AI provider answered, but the response was unusable (empty/no choices)."""


class OpenRouterClient:
    """Thin async wrapper around OpenRouter's chat-completions endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str = OPENROUTER_BASE_URL,
        timeout_seconds: float = DEFAULT_OPENROUTER_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        http_client: Any | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("An OpenRouter API key is required")
        if not model:
            raise ValueError("An OpenRouter model name is required")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")

        self._model = model
        self._closed = False
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url.rstrip("/"),
            "timeout": timeout_seconds,
            "max_retries": max_retries,
            # Optional attribution header recommended by OpenRouter.
            "default_headers": {"X-Title": "Kalayab"},
        }
        if http_client is not None:
            client_kwargs["http_client"] = http_client
        self._client = AsyncOpenAI(**client_kwargs)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: Any | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> OpenRouterClient:
        return cls(
            api_key=settings.openrouter_api_key,
            model=settings.openrouter_model,
            base_url=settings.openrouter_base_url,
            timeout_seconds=settings.openrouter_timeout_seconds,
            max_retries=max_retries,
            http_client=http_client,
        )

    def __repr__(self) -> str:
        return f"OpenRouterClient(model={self._model!r})"

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._client.close()

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float | None = DEFAULT_TEMPERATURE,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat-completions request and return the assistant text."""

        if self._closed:
            raise AgentUnavailableError("OpenRouter client is closed")
        if not messages:
            raise ValueError("messages must not be empty")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        request: dict[str, Any] = {
            "model": self._model,
            "messages": [dict(message) for message in messages],
        }
        if temperature is not None:
            request["temperature"] = temperature
        if max_tokens is not None:
            request["max_tokens"] = max_tokens

        try:
            response = await self._client.chat.completions.create(**request)
        except openai.APITimeoutError as exc:
            logger.warning("OpenRouter request timed out")
            raise AgentTimeoutError("OpenRouter request timed out") from exc
        except openai.APIConnectionError as exc:
            logger.warning("OpenRouter connection failed: %s", type(exc).__name__)
            raise AgentUnavailableError("OpenRouter connection failed") from exc
        except openai.RateLimitError as exc:
            logger.warning("OpenRouter rate limited the request (HTTP 429)")
            raise AgentUnavailableError(
                "OpenRouter rate limited the request (HTTP 429)", status_code=429
            ) from exc
        except openai.APIStatusError as exc:
            logger.warning("OpenRouter returned HTTP %s", exc.status_code)
            raise AgentUnavailableError(
                f"OpenRouter returned HTTP {exc.status_code}", status_code=exc.status_code
            ) from exc
        except openai.OpenAIError as exc:
            logger.warning("OpenRouter request failed: %s", type(exc).__name__)
            raise AgentUnavailableError("OpenRouter request failed") from exc

        return _extract_reply_text(response)


def _extract_reply_text(response: Any) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        raise AgentResponseError("OpenRouter returned no choices")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)

    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        # Some OpenRouter models return content as a list of text parts.
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                value = part.get("text")
            else:
                value = getattr(part, "text", None)
            if isinstance(value, str):
                parts.append(value)
        text = "".join(parts)
    else:
        text = ""

    text = text.strip()
    if not text:
        raise AgentResponseError("OpenRouter returned an empty reply")
    return text


class ConversationHistory(Protocol):
    """Storage interface for per-user conversation messages."""

    async def recent_messages(self, user_id: int, *, max_turns: int) -> list[dict[str, str]]: ...

    async def add_exchange(self, user_id: int, user_text: str, assistant_text: str) -> None: ...

    async def clear(self, user_id: int) -> None: ...


class InMemoryHistory:
    """In-memory history store (default when no persistent store is supplied)."""

    def __init__(self) -> None:
        self._histories: dict[int, list[dict[str, str]]] = {}

    async def recent_messages(self, user_id: int, *, max_turns: int) -> list[dict[str, str]]:
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        history = self._histories.get(user_id, [])
        return [dict(message) for message in history[-(2 * max_turns):]]

    async def add_exchange(self, user_id: int, user_text: str, assistant_text: str) -> None:
        history = self._histories.setdefault(user_id, [])
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": assistant_text})

    async def clear(self, user_id: int) -> None:
        self._histories.pop(user_id, None)

    def messages_for(self, user_id: int) -> list[dict[str, str]]:
        """Return a copy of all stored messages for a user (for tests/debugging)."""

        return [dict(message) for message in self._histories.get(user_id, [])]


class ConversationAgent:
    """Per-user Persian conversation on top of :class:`OpenRouterClient`.

    Conversation history comes from an injected ``ConversationHistory`` store
    (SQLite in production, :class:`InMemoryHistory` by default). Turns for the
    same user are serialized with a per-user lock; different users run
    concurrently.
    """

    def __init__(
        self,
        client: OpenRouterClient,
        *,
        history: ConversationHistory | None = None,
        max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
        temperature: float = DEFAULT_REPLY_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_REPLY_TOKENS,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        if max_history_turns <= 0:
            raise ValueError("max_history_turns must be positive")
        self._client = client
        self._history: ConversationHistory = history if history is not None else InMemoryHistory()
        self._max_history_turns = max_history_turns
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._system_prompt = system_prompt
        self._locks: dict[int, asyncio.Lock] = {}

    @staticmethod
    def _validate_user_id(user_id: Any) -> int:
        if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
            raise ValueError("user_id must be a positive integer")
        return user_id

    async def reply(self, user_id: int, text: str) -> str:
        """Return the assistant reply for ``text`` and persist the turn."""

        user_id = self._validate_user_id(user_id)
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("text must not be empty")

        lock = self._locks.setdefault(user_id, asyncio.Lock())
        async with lock:
            try:
                history = await self._history.recent_messages(
                    user_id, max_turns=self._max_history_turns
                )
            except Exception as exc:
                logger.warning("Could not load conversation history: %s", type(exc).__name__)
                raise AgentUnavailableError("Conversation history unavailable") from exc

            messages: list[dict[str, str]] = [
                {"role": "system", "content": self._system_prompt},
                *history,
                {"role": "user", "content": cleaned},
            ]
            answer = await self._client.complete(
                messages,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
            try:
                await self._history.add_exchange(user_id, cleaned, answer)
            except Exception as exc:
                logger.warning("Could not persist conversation turn: %s", type(exc).__name__)
                raise AgentUnavailableError("Conversation history could not be saved") from exc
            return answer

    async def clear_history(self, user_id: int) -> None:
        user_id = self._validate_user_id(user_id)
        lock = self._locks.setdefault(user_id, asyncio.Lock())
        async with lock:
            try:
                await self._history.clear(user_id)
            except Exception as exc:
                logger.warning("Could not clear conversation history: %s", type(exc).__name__)
                raise AgentUnavailableError("Conversation history could not be cleared") from exc

    def __repr__(self) -> str:
        return "ConversationAgent()"
