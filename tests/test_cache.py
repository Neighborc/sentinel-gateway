"""Semantic cache tests against an embedded (in-memory) Qdrant + fastembed.

Skipped automatically if the embedding model can't be loaded (e.g. offline, no
cached weights), so the suite stays green without network access.
"""

from __future__ import annotations

import asyncio

import pytest

from src.services.cache import SemanticCache


async def _make_cache() -> SemanticCache:
    from src import config

    config.settings.cache_enabled = True
    config.settings.qdrant_url = ":memory:"

    cache = SemanticCache()
    await cache.startup()
    return cache


def test_hit_on_near_identical_prompt() -> None:
    async def scenario() -> str | None:
        cache = await _make_cache()
        if not cache.enabled:
            return "__skip__"
        try:
            await cache.populate(
                "user: What is the capital of France?",
                "The capital of France is Paris.",
            )
            # A near-identical prompt should clear the 0.95 cosine threshold.
            return await cache.lookup("user: What's the capital of France?")
        finally:
            await cache.shutdown()

    result = asyncio.run(scenario())
    if result == "__skip__":
        pytest.skip("embedding backend unavailable (likely offline)")
    assert result == "The capital of France is Paris."


def test_miss_on_unrelated_prompt() -> None:
    async def scenario() -> str | None:
        cache = await _make_cache()
        if not cache.enabled:
            return "__skip__"
        try:
            await cache.populate(
                "user: What is the capital of France?",
                "The capital of France is Paris.",
            )
            return await cache.lookup("user: How do I bake sourdough bread?")
        finally:
            await cache.shutdown()

    result = asyncio.run(scenario())
    if result == "__skip__":
        pytest.skip("embedding backend unavailable (likely offline)")
    assert result is None
