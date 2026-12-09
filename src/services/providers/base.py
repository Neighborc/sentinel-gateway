"""Provider abstraction (Component #4 core).

A provider is an adapter that turns some upstream's native stream into the
gateway's OpenAI-compatible SSE frames. The resilient wrapper in
``llm_provider.py`` sits *above* providers and drives retries/backoff/fallback,
so the primary and fallback pools can be different providers entirely.

Contract: ``stream()`` is an async generator yielding SSE ``bytes``. Failures
raised **before the first chunk** are considered stream-open failures and are
retryable; once a chunk is yielded the response is committed to the client and
cannot be retried or swapped.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from src.schemas import ChatCompletionRequest

# HTTP statuses worth retrying on a transient upstream failure.
RETRYABLE_STATUS = {429, 500, 503}


class ProviderExhaustedError(RuntimeError):
    """Raised when a provider exhausts its retry budget before the first token."""


class Provider(ABC):
    """Streaming access to one upstream pool."""

    name: str = "base"

    @abstractmethod
    def available(self) -> bool:
        """True when this provider has the credentials/config to serve traffic."""

    @abstractmethod
    def resolve_model(self, request: ChatCompletionRequest) -> str:
        """The model id this provider will use for ``request``."""

    @abstractmethod
    def stream(
        self, request: ChatCompletionRequest, response_id: str
    ) -> AsyncIterator[bytes]:
        """Yield OpenAI-compatible SSE byte frames for ``request``."""

    def is_retryable(self, exc: Exception) -> bool:
        """Whether a failure while opening the stream should be retried.

        Default keys off an HTTP ``status_code`` attribute; providers override
        to add transport-level exception types.
        """
        return getattr(exc, "status_code", None) in RETRYABLE_STATUS

    async def complete_json(
        self, *, system: str, user: str, model: str, schema: dict | None = None
    ) -> str | None:
        """Single-shot, non-streaming completion that returns raw JSON text.

        Used for cheap out-of-band tasks (e.g. intent classification) that want a
        structured answer rather than a token stream. Returns ``None`` when the
        provider can't serve a structured completion (no credentials, unsupported
        SDK, or any upstream error) so callers can fail open to a fallback.
        """
        return None
