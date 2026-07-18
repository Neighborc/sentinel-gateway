"""Resiliency & Fallback Engine (Component #4).

A fault-tolerant, provider-agnostic streaming wrapper. It selects a **primary**
and a **fallback** provider (which may be different upstreams entirely — e.g.
OpenAI primary with a Bedrock/Claude backup, or a local mock), and:

  * Guards the primary with an exponential **full-jitter** backoff loop
    (max ``settings.max_retries`` attempts) that retries only transient failures
    (HTTP 429/500/503 and connection/timeout errors).
  * Applies retries **only up to the first streamed chunk**. Once a token has
    reached the client the response is committed — mid-stream failures propagate
    rather than replaying a partial answer.
  * On exhaustion *before the first token*, transparently degrades to the
    fallback pool and flags the switch with a metric alert.

The public surface is a single async generator, :meth:`LLMProvider.stream`,
yielding OpenAI-compatible SSE ``bytes`` ready to forward to the client.

SSE frame helpers live in :mod:`src.services.sse`; they are re-exported here for
backwards compatibility with existing imports.
"""

from __future__ import annotations

import asyncio
import random
import uuid
from collections.abc import AsyncIterator

from src.config import settings
from src.observability import emit_alert
from src.schemas import ChatCompletionRequest
from src.services.providers import (
    Provider,
    ProviderExhaustedError,
    select_fallback,
    select_primary,
)
from src.services.sse import SSE_DONE, sse_chunk, sse_stop  # re-exported

__all__ = [
    "LLMProvider",
    "provider",
    "sse_chunk",
    "sse_stop",
    "SSE_DONE",
    "ProviderExhaustedError",
]


class LLMProvider:
    """Resilient, provider-agnostic streaming access to the model pool."""

    def __init__(self) -> None:
        self.primary: Provider = select_primary()
        self.fallback: Provider = select_fallback()

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        """Yield SSE byte chunks for ``request``, with retries and fallback."""
        response_id = f"chatcmpl-{uuid.uuid4().hex}"
        try:
            async for chunk in self._stream_with_retries(
                self.primary, request, response_id
            ):
                yield chunk
        except ProviderExhaustedError as exc:
            await emit_alert(
                "provider_fallback",
                reason=str(exc),
                primary=self.primary.name,
                fallback=self.fallback.name,
            )
            async for chunk in self.fallback.stream(request, response_id):
                yield chunk

    async def _stream_with_retries(
        self, provider: Provider, request: ChatCompletionRequest, response_id: str
    ) -> AsyncIterator[bytes]:
        """Stream from ``provider``, retrying transient failures that occur
        before the first chunk. Raises :class:`ProviderExhaustedError` if the
        stream never opens within the retry budget."""
        last_error: Exception | None = None

        for attempt in range(1, settings.max_retries + 1):
            gen = provider.stream(request, response_id)
            try:
                first = await gen.__anext__()
            except StopAsyncIteration:
                return  # empty but successful stream
            except Exception as exc:  # narrowed by provider.is_retryable
                await gen.aclose()
                if not provider.is_retryable(exc):
                    raise
                last_error = exc
                if attempt < settings.max_retries:
                    await asyncio.sleep(self._backoff_delay(attempt))
                continue

            # First chunk obtained: the response is committed. No more retries —
            # a mid-stream failure here propagates to the caller.
            yield first
            async for chunk in gen:
                yield chunk
            return

        raise ProviderExhaustedError(
            f"{provider.name} failed after {settings.max_retries} attempts: "
            f"{last_error}"
        )

    @staticmethod
    def _backoff_delay(attempt: int) -> float:
        """Exponential backoff with full jitter, capped at the configured max."""
        ceiling = min(
            settings.backoff_max_seconds,
            settings.backoff_base_seconds * (2 ** (attempt - 1)),
        )
        return random.uniform(0.0, ceiling)


# Process-wide singleton; provider clients are safe to share across requests.
provider = LLMProvider()
