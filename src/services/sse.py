"""OpenAI-compatible Server-Sent Events frame helpers.

The single wire format every producer in the gateway emits — live upstreams,
cache replays, the mock pool, and routed sub-agent answers all serialize to
these frames, so they are indistinguishable to the downstream client.

Kept in a dependency-free leaf module so both the provider layer and the cache
can import it without an import cycle.
"""

from __future__ import annotations

import json
import time


def sse_chunk(content: str, *, model: str, response_id: str) -> bytes:
    """Serialize a single content delta as a ``chat.completion.chunk`` SSE line."""
    payload = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "delta": {"content": content}, "finish_reason": None}
        ],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


def sse_stop(*, model: str, response_id: str, usage: dict | None = None) -> bytes:
    """Serialize the terminal chunk (finish_reason=stop) with optional usage."""
    payload = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode()


SSE_DONE: bytes = b"data: [DONE]\n\n"
