"""Deterministic local provider — used when no upstream is configured.

Lets the gateway boot and stream out of the box with zero credentials, and
serves as the default fallback pool.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from src.schemas import ChatCompletionRequest
from src.services.providers.base import Provider
from src.services.sse import SSE_DONE, sse_chunk, sse_stop


class MockProvider(Provider):
    name = "mock"

    def available(self) -> bool:
        return True

    def resolve_model(self, request: ChatCompletionRequest) -> str:
        return request.model or "sentinel-mock"

    async def stream(
        self, request: ChatCompletionRequest, response_id: str
    ) -> AsyncIterator[bytes]:
        model = self.resolve_model(request)
        reply = (
            "[sentinel mock] Received your prompt "
            f"({len(request.messages)} message(s)). Configure a provider API key "
            "to reach a live upstream."
        )
        for word in reply.split(" "):
            yield sse_chunk(word + " ", model=model, response_id=response_id)
            await asyncio.sleep(0.01)  # simulate token pacing

        prompt_tokens = len(request.prompt_text().split())
        completion_tokens = len(reply.split())
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        yield sse_stop(model=model, response_id=response_id, usage=usage)
        yield SSE_DONE
