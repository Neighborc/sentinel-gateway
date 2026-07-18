"""Sentinel Gateway — FastAPI application entrypoint.

Wires the streaming-metrics middleware, lifespan-managed services (the semantic
cache), and the gateway router. Run locally with::

    uv run uvicorn src.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI

from src.config import settings
from src.gateway.middleware import StreamingMetricsMiddleware
from src.gateway.routes import router as gateway_router
from src.agents.classifier import classifier
from src.services.cache import cache
from src.services.llm_provider import provider


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Start and stop long-lived services around the server's lifetime."""
    await cache.startup()
    try:
        yield
    finally:
        await cache.shutdown()


app = FastAPI(
    title="Sentinel Gateway",
    version="0.1.0",
    summary="Async, streaming-aware LLM proxy with caching, routing, and fallback.",
    lifespan=lifespan,
)

# Pure-ASGI middleware: measures TTFT/throughput without buffering the stream.
app.add_middleware(StreamingMetricsMiddleware)

app.include_router(gateway_router)


@app.get("/health", tags=["ops"])
async def health() -> dict[str, object]:
    """Liveness probe with a snapshot of active capabilities."""
    return {
        "status": "ok",
        "environment": settings.environment,
        "primary_provider": provider.primary.name,
        "fallback_provider": provider.fallback.name,
        "live_upstream": settings.has_primary_provider,
        "cache_enabled": settings.cache_enabled,
        "classifier": "llm" if classifier.uses_llm else "heuristic",
    }
