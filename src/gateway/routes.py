"""Gateway HTTP routes.

Exposes the core streaming chat endpoint. The request path is:

    client -> semantic cache -> supervisor (route/dispatch) -> resilient provider

The endpoint always speaks Server-Sent Events for ``stream=true`` (the default);
for ``stream=false`` it aggregates the same internal SSE stream into a single
OpenAI-shaped completion object so existing clients keep working.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse

from src.agents.supervisor import supervisor
from src.config import settings
from src.services.cache import cache
from src.schemas import ChatCompletionRequest

router = APIRouter(prefix="/v1/gateway", tags=["gateway"])

# Headers that keep proxies/load balancers from buffering an SSE stream.
_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

# Strong references to fire-and-forget cache writes so they aren't GC'd.
_cache_tasks: set[asyncio.Task[None]] = set()


@router.post("/chat")
async def chat(request: ChatCompletionRequest):
    """Core streaming chat-completion endpoint.

    Checks the semantic cache first; on a miss, hands the request to the
    Supervisor which routes to a sub-agent or streams from the resilient
    provider pool.
    """
    model = request.model or settings.primary_model
    response_id = f"chatcmpl-{uuid.uuid4().hex}"

    prompt = request.prompt_text()

    async def event_source() -> AsyncIterator[bytes]:
        cached = await cache.lookup(prompt)
        if cached is not None:
            async for chunk in cache.replay_as_stream(
                cached, model=model, response_id=response_id
            ):
                yield chunk
            return

        # Miss: stream live while teeing the assistant text for the cache.
        collected: list[str] = []
        async for chunk in supervisor.handle(request):
            collected.append(_delta_text(chunk))
            yield chunk

        text = "".join(collected)
        if text:
            task = asyncio.create_task(cache.populate(prompt, text))
            _cache_tasks.add(task)
            task.add_done_callback(_cache_tasks.discard)

    if request.stream:
        return StreamingResponse(
            event_source(),
            media_type="text/event-stream",
            headers=_SSE_HEADERS,
        )

    # Non-streaming clients: drain the SSE stream into one completion object.
    content = await _collect_stream(event_source())
    return JSONResponse(_as_completion(content, model=model, response_id=response_id))


def _delta_text(raw: bytes) -> str:
    """Extract the assistant ``delta.content`` text from an SSE byte chunk.

    Returns ``""`` for keep-alives, the terminal marker, or unparseable lines.
    """
    parts: list[str] = []
    for line in raw.split(b"\n"):
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[len(b"data:") :].strip()
        if payload in (b"", b"[DONE]"):
            continue
        try:
            delta = json.loads(payload)["choices"][0].get("delta", {})
        except (json.JSONDecodeError, KeyError, IndexError):
            continue
        if delta.get("content"):
            parts.append(delta["content"])
    return "".join(parts)


async def _collect_stream(source: AsyncIterator[bytes]) -> str:
    """Reduce an SSE byte stream into the concatenated assistant text."""
    parts: list[str] = []
    async for raw in source:
        parts.append(_delta_text(raw))
    return "".join(parts)


def _as_completion(content: str, *, model: str, response_id: str) -> dict:
    """Wrap aggregated text in an OpenAI ``chat.completion`` object."""
    return {
        "id": response_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }
