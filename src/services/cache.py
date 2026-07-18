"""Semantic Cache Layer (Component #2) — async vector cache abstraction.

Flow:
  1. Embed the incoming prompt with a lightweight model (``fastembed``).
  2. Query Qdrant for the nearest neighbour; accept only cosine similarity
     ``>= settings.cache_similarity_threshold`` (0.95).
  3. **Hit**  -> replay the stored response as a mock stream, skipping the LLM.
     **Miss** -> caller runs the LLM, then ``populate()`` writes the new entry.

Enabled via ``CACHE_ENABLED=true``. The embedder (ONNX, CPU-bound) runs in a
worker thread so it never blocks the event loop. Every backend operation is
**fail-open**: any error downgrades the cache to a no-op rather than breaking a
request. Point ``QDRANT_URL`` at ``:memory:`` to run fully in-process.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator

from src.config import settings
from src.observability import emit_alert
from src.services.sse import SSE_DONE, sse_chunk, sse_stop


class SemanticCache:
    """Cosine-similarity cache over prompt embeddings, backed by Qdrant."""

    def __init__(self) -> None:
        self.enabled = settings.cache_enabled
        self._client = None  # qdrant_client.AsyncQdrantClient
        self._embedder = None  # fastembed.TextEmbedding
        self._dim: int | None = None
        self._lock = asyncio.Lock()

    async def startup(self) -> None:
        """Initialize the embedder and vector client. No-op while disabled.

        Any failure disables the cache (fail-open) instead of crashing the
        gateway, and is surfaced as an alert.
        """
        if not self.enabled:
            return
        try:
            from fastembed import TextEmbedding
            from qdrant_client import AsyncQdrantClient, models

            self._embedder = TextEmbedding(model_name=settings.embedding_model)
            # Probe once to discover the vector dimensionality.
            probe = await asyncio.to_thread(self._embed_sync, "dimension probe")
            self._dim = len(probe)

            if settings.qdrant_in_memory:
                self._client = AsyncQdrantClient(location=":memory:")
            else:
                self._client = AsyncQdrantClient(url=settings.qdrant_url)

            if not await self._client.collection_exists(settings.qdrant_collection):
                await self._client.create_collection(
                    collection_name=settings.qdrant_collection,
                    vectors_config=models.VectorParams(
                        size=self._dim, distance=models.Distance.COSINE
                    ),
                )
        except Exception as exc:  # pragma: no cover - depends on env/network
            self.enabled = False
            await emit_alert("cache_disabled", reason=repr(exc))

    async def shutdown(self) -> None:
        if self._client is not None:
            try:
                await self._client.close()
            except Exception:
                pass

    async def lookup(self, prompt: str) -> str | None:
        """Return a cached response for a semantically-equivalent prompt.

        Returns ``None`` on a miss, when disabled, or on any backend error.
        """
        if not self.enabled or self._client is None:
            return None
        try:
            vector = await asyncio.to_thread(self._embed_sync, prompt)
            response = await self._client.query_points(
                collection_name=settings.qdrant_collection,
                query=vector,
                limit=1,
                with_payload=True,
                score_threshold=self._threshold,
            )
            points = response.points
            if points and points[0].score >= self._threshold:
                payload = points[0].payload or {}
                text = payload.get("text")
                return text if isinstance(text, str) else None
            return None
        except Exception:
            return None

    async def populate(self, prompt: str, response_text: str) -> None:
        """Upsert a new prompt->response entry. No-op if disabled or empty."""
        if not self.enabled or self._client is None or not response_text:
            return
        try:
            from qdrant_client import models

            vector = await asyncio.to_thread(self._embed_sync, prompt)
            point = models.PointStruct(
                id=uuid.uuid4().hex,
                vector=vector,
                payload={"text": response_text, "prompt": prompt},
            )
            # In-memory client is not concurrency-safe; guard writes.
            async with self._lock:
                await self._client.upsert(
                    collection_name=settings.qdrant_collection, points=[point]
                )
        except Exception:
            return

    def _embed_sync(self, text: str) -> list[float]:
        """Synchronous embedding, run via ``asyncio.to_thread``."""
        assert self._embedder is not None
        vector = next(iter(self._embedder.embed([text])))
        return vector.tolist()

    @property
    def _threshold(self) -> float:
        return settings.cache_similarity_threshold

    async def replay_as_stream(
        self, response_text: str, *, model: str, response_id: str
    ) -> AsyncIterator[bytes]:
        """Emit a cached response as an OpenAI-compatible SSE stream, so a cache
        hit is indistinguishable from a live completion to the downstream client."""
        yield sse_chunk(response_text, model=model, response_id=response_id)
        yield sse_stop(model=model, response_id=response_id)
        yield SSE_DONE


cache = SemanticCache()
