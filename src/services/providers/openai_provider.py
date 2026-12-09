"""OpenAI-compatible provider adapter.

Streams from any OpenAI-compatible Chat Completions endpoint and re-serializes
each delta into the gateway's SSE frames.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from src.config import settings
from src.schemas import ChatCompletionRequest
from src.services.providers.base import RETRYABLE_STATUS, Provider
from src.services.sse import SSE_DONE, sse_chunk, sse_stop

try:  # keep import failures non-fatal so unrelated tests still import the module
    import openai
    from openai import AsyncOpenAI
except Exception:  # pragma: no cover - defensive
    openai = None  # type: ignore[assignment]
    AsyncOpenAI = None  # type: ignore[assignment]


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self) -> None:
        self._client: AsyncOpenAI | None = None
        if settings.openai_api_key and AsyncOpenAI is not None:
            self._client = AsyncOpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
            )

    def available(self) -> bool:
        return self._client is not None

    def resolve_model(self, request: ChatCompletionRequest) -> str:
        return request.model or settings.openai_model

    async def stream(
        self, request: ChatCompletionRequest, response_id: str
    ) -> AsyncIterator[bytes]:
        assert self._client is not None
        model = self.resolve_model(request)
        # Opening the stream (the awaited create) is where retryable failures
        # surface; the wrapper retries only up to the first yielded chunk.
        events = await self._client.chat.completions.create(
            model=model,
            messages=[m.model_dump() for m in request.messages],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            stream=True,
        )
        async for event in events:
            choice = event.choices[0] if event.choices else None
            delta = getattr(choice, "delta", None) if choice else None
            content = getattr(delta, "content", None) if delta else None
            if content:
                yield sse_chunk(content, model=model, response_id=response_id)
        yield sse_stop(model=model, response_id=response_id)
        yield SSE_DONE

    def is_retryable(self, exc: Exception) -> bool:
        if getattr(exc, "status_code", None) in RETRYABLE_STATUS:
            return True
        if openai is not None and isinstance(
            exc, (openai.APIConnectionError, openai.APITimeoutError)
        ):
            return True
        return False

    async def complete_json(
        self, *, system: str, user: str, model: str, schema: dict | None = None
    ) -> str | None:
        if self._client is None:
            return None
        # JSON mode guarantees the body parses; temperature 0 keeps routing stable.
        resp = await self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
            max_tokens=256,
            response_format={"type": "json_object"},
            stream=False,
        )
        return resp.choices[0].message.content
