"""Retrieval backend for the DataRetrievalAgent (Component #3).

A small, dependency-free retriever so the ``data_retrieval`` route is a *working*
grounded-answer path rather than a stub — and an abstraction seam so a real
vector/DB/web backend can drop in without touching the agent.

The default :class:`KeywordRetriever` scores documents by term overlap (a compact
TF weighting with stopword removal) over an in-process corpus. It is fully
deterministic and offline, which keeps the retrieval path testable in CI. To go
semantic, implement :class:`Retriever` against Qdrant + fastembed (the embedding
stack already lives in ``services/cache.py``) and swap the module-level
``retriever`` — the agent contract is unchanged.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in into is it its of on or "
    "that the this to was what when where which who why with you your".split()
)


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Document:
    """A retrievable unit of knowledge."""

    id: str
    text: str
    source: str


@dataclass(frozen=True)
class RetrievedDocument:
    """A document paired with its relevance score for a query."""

    document: Document
    score: float


@runtime_checkable
class Retriever(Protocol):
    """Contract for a retrieval backend. Return the top matches, best first."""

    async def search(self, query: str, *, k: int = 3) -> list[RetrievedDocument]: ...


# A tiny seed corpus describing the gateway itself, so the retrieval path returns
# meaningful, citable answers out of the box (e.g. "what is the semantic cache").
_SEED_CORPUS: tuple[Document, ...] = (
    Document(
        id="semantic-cache",
        source="design.md#semantic-cache",
        text=(
            "The semantic cache embeds each incoming prompt and searches a Qdrant "
            "vector store for a near-duplicate, serving the stored response when "
            "cosine similarity clears the threshold. It cuts cost and latency for "
            "reworded but equivalent prompts and is fail-open: any cache error "
            "downgrades to a normal live request."
        ),
    ),
    Document(
        id="ttft-metrics",
        source="design.md#metrics",
        text=(
            "Pure-ASGI streaming middleware measures time-to-first-token by "
            "stamping a timer on the first non-empty response chunk, then tallies "
            "bytes and sniffs token usage without buffering or mutating the stream, "
            "so client streaming latency is unaffected."
        ),
    ),
    Document(
        id="resiliency-fallback",
        source="design.md#resiliency",
        text=(
            "The resiliency engine retries a provider on transient failures with "
            "full-jitter exponential backoff, retrying only up to the first "
            "streamed token. If the primary pool is exhausted it fails over to a "
            "fallback provider, which may be a different upstream such as Bedrock."
        ),
    ),
    Document(
        id="intent-routing",
        source="design.md#supervisor",
        text=(
            "The supervisor classifies each request's intent into passthrough, "
            "data retrieval, or code execution. A zero-latency keyword heuristic "
            "runs by default; an opt-in cheap-model structured-output pass can "
            "route more accurately while keeping frontier models off the decision."
        ),
    ),
    Document(
        id="multi-provider",
        source="design.md#providers",
        text=(
            "Each upstream is an adapter that translates its native stream into "
            "one OpenAI-compatible wire format, so OpenAI, Anthropic Claude, and "
            "Bedrock are interchangeable. Primary and fallback pools are selected "
            "by configuration and can be different providers."
        ),
    ),
)


class KeywordRetriever:
    """Deterministic term-overlap retriever over an in-process corpus.

    Scores a document by summing, over the query terms it contains, a TF weight
    ``1 + log(term_frequency)`` scaled by the fraction of query terms matched —
    rewarding documents that cover more of the query. No network, no model
    download; ideal as a default and for tests.
    """

    def __init__(self, corpus: tuple[Document, ...] = _SEED_CORPUS) -> None:
        self._corpus = corpus
        self._doc_tokens = {doc.id: _tokenize(doc.text) for doc in corpus}

    async def search(self, query: str, *, k: int = 3) -> list[RetrievedDocument]:
        query_terms = set(_tokenize(query))
        if not query_terms:
            return []

        scored: list[RetrievedDocument] = []
        for doc in self._corpus:
            tokens = self._doc_tokens[doc.id]
            matched = query_terms.intersection(tokens)
            if not matched:
                continue
            tf = sum(1 + math.log(tokens.count(term)) for term in matched)
            coverage = len(matched) / len(query_terms)
            scored.append(RetrievedDocument(document=doc, score=tf * coverage))

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]


# Swap this for an embedding-backed retriever to go semantic; the agent is agnostic.
retriever: Retriever = KeywordRetriever()
