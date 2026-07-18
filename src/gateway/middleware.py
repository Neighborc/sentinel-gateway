"""Streaming-aware metrics middleware (Component #1).

A *pure ASGI* middleware — not ``BaseHTTPMiddleware`` — because we must observe
the response as it streams without buffering it. Buffering would defeat the
whole point: Time-to-First-Token (TTFT) is only meaningful if we forward each
SSE chunk to the client the instant it is produced.

Responsibilities:
  * Stamp ``perf_counter()`` on request entry.
  * Stamp ``perf_counter()`` the moment the first non-empty body chunk is sent
    downstream to compute TTFT.
  * Cheaply sniff token counts out of the SSE byte chunks *without* mutating the
    stream that flows to the client.
  * Hand the finished metric record to a background task so logging never sits
    on the response hot path.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.observability import emit_metrics

# Strong references to in-flight background log tasks so the event loop does not
# garbage-collect them before they finish (see asyncio.create_task docs).
_background_tasks: set[asyncio.Task[None]] = set()

# Matches OpenAI-style usage token fields inside an SSE ``data:`` line without
# needing to fully JSON-decode every chunk on the hot path.
_TOKEN_FIELD_RE = re.compile(
    rb'"(prompt_tokens|completion_tokens|total_tokens)"\s*:\s*(\d+)'
)


class StreamingMetricsMiddleware:
    """Capture TTFT, byte throughput, and token usage for streamed responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        state: dict[str, Any] = {
            "path": scope.get("path", ""),
            "method": scope.get("method", ""),
            "status": None,
            "ttft_ms": None,
            "bytes": 0,
            "tokens": {},
        }

        async def instrumented_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                state["status"] = message["status"]

            elif message["type"] == "http.response.body":
                body: bytes = message.get("body", b"")
                if body:
                    if state["ttft_ms"] is None:
                        state["ttft_ms"] = (time.perf_counter() - started) * 1000.0
                    state["bytes"] += len(body)
                    _sniff_tokens(body, state["tokens"])

            # Always forward the *unmodified* message to the client.
            await send(message)

        try:
            await self.app(scope, receive_wrapped(receive), instrumented_send)
        finally:
            state["total_ms"] = (time.perf_counter() - started) * 1000.0
            # Yield the log write to a background task so we never block the
            # client's final chunk on I/O.
            task = asyncio.create_task(emit_metrics(dict(state)))
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)


def receive_wrapped(receive: Receive) -> Receive:
    """Pass-through for the receive channel (kept as a seam for request-side
    instrumentation such as request-body sizing)."""
    return receive


def _sniff_tokens(chunk: bytes, sink: dict[str, int]) -> None:
    """Best-effort extraction of usage counts from an SSE byte chunk.

    Never raises and never mutates the chunk. Prefers a cheap regex; only falls
    back to a JSON parse when the chunk looks like it carries a ``usage`` block.
    """
    for field, value in _TOKEN_FIELD_RE.findall(chunk):
        try:
            sink[field.decode()] = int(value)
        except (ValueError, UnicodeDecodeError):
            continue

    if b'"usage"' in chunk and "total_tokens" not in sink:
        for line in chunk.split(b"\n"):
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[len(b"data:") :].strip()
            if payload in (b"", b"[DONE]"):
                continue
            try:
                usage = json.loads(payload).get("usage") or {}
            except json.JSONDecodeError:
                continue
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if isinstance(usage.get(key), int):
                    sink[key] = usage[key]
