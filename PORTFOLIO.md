# Sentinel Gateway: Building an LLM Proxy That Never Drops a Token

*A portfolio deep-dive into a streaming-aware gateway with semantic caching, intent routing, provider fallback, and a sandbox that refuses to cheat.*

---

Every team shipping on top of LLMs eventually hits the same three walls:

1. **You don't know what you're spending** until the invoice arrives.
2. **You pay frontier-model prices for questions you've already answered.**
3. **One upstream 429 at the wrong moment** takes your feature down.

Sentinel Gateway is my answer to all three — an async, streaming-aware proxy that sits between your applications and one or more LLM providers. Existing OpenAI-compatible clients point at it with **only a base-URL change**, and in return they get per-request cost/latency telemetry, a semantic cache, cheap intent routing, and cross-provider failover.

The design principle that shaped every component: **the client always gets a clean SSE stream.** Everything the gateway does — instrumentation, caching, routing, fallback — happens without ever buffering or blocking the token stream.

```
        client (OpenAI-compatible SSE)
                 │
   ┌─────────────▼──────────────┐
   │ StreamingMetricsMiddleware │  pure ASGI — TTFT, bytes, token sniffing
   └─────────────┬──────────────┘  (never buffers the stream)
                 │
         POST /v1/gateway/chat
                 │
        ┌────────▼────────┐   hit
        │  Semantic Cache │────────► replay stored answer as SSE (skip LLM)
        └────────┬────────┘
                 │ miss
        ┌────────▼────────┐
        │   Supervisor    │  classify intent → route
        └───┬─────────┬───┘
   passthrough    specialized
            │         │
            │   DataRetrieval / CodeExecution sub-agents
            │         │
        ┌───▼─────────▼───┐
        │  LLM Provider   │  retries + jittered backoff + fallback pool
        └────────┬────────┘
                 │
       OpenAI-compatible SSE bytes ──► (teed into cache on miss)
```

**Stack:** Python 3.12+ · FastAPI/ASGI · pydantic · Qdrant + fastembed · OpenAI, Anthropic, and Bedrock SDKs · `uv` · pytest (34 tests, all offline-capable). About 1,900 lines of source, fully runnable with **zero credentials** — every path has a deterministic local fallback.

What follows are the five engineering decisions I think are worth reading about.

---

## 1. Measuring time-to-first-token without ruining it

The first thing a gateway should give you is honest latency numbers — especially **TTFT** (time to first token), the metric users actually feel.

The obvious FastAPI approach, `BaseHTTPMiddleware`, silently buffers response bodies. Wrap a streaming response in it and your "time to first token" becomes "time to last token." So the metrics layer is **pure ASGI**: it wraps the raw `send` callable, stamps `perf_counter()` on the first non-empty body chunk, tallies bytes, and cheaply sniffs token counts from the SSE frames — always forwarding each chunk unmodified.

Metric emission happens in a background task, so logging never sits on the response hot path. The result is real observability with effectively zero streaming overhead: `status:200, ttft_ms:~4, tokens:{...}` on every request, in a structured-JSON shape CloudWatch ingests verbatim.

## 2. A semantic cache that can never break a request

Exact-match caching is nearly useless for chat — users never phrase things the same way twice. Sentinel's cache is **semantic**: each prompt is embedded locally (fastembed, run in a worker thread so ONNX inference never blocks the event loop) and matched against Qdrant with a cosine-similarity threshold of 0.95.

- **Hit** → the stored answer is replayed as an SSE stream. The LLM is never touched; the client can't tell the difference.
- **Miss** → the live stream is *teed*: the client gets tokens in real time while the assistant text accumulates, and a background task upserts `{embedding → answer}` after `[DONE]`.

The verified behavior is the fun part: ask *"What is the capital of France?"*, then ask *"Whats the capital of France?"* — typo and all — and the second request comes back as a cache replay. Unrelated prompts correctly miss.

The rule I held throughout: **fail open.** A cache error, a down Qdrant, a failed embedding — all of it returns `None` and the request proceeds to the LLM. A cache problem can never become a request failure. (`QDRANT_URL=:memory:` runs an embedded store, so dev and CI need no infrastructure.)

## 3. Retry semantics that respect the nature of streaming

Retry logic for streaming responses has a subtlety most wrappers get wrong: **once a token reaches the client, the response is committed.** You can't un-send half an answer.

So the resilient provider wrapper applies retries — with jittered exponential backoff on 429/5xx and connection errors — **only up to the first streamed chunk**. If the upstream fails to *open* the stream within the retry budget, the fallback pool engages. If it fails mid-stream, the error propagates honestly instead of splicing a second, inconsistent answer onto the first.

Because the fallback pool is just another provider behind the same interface, failover can be **cross-provider**: primary Claude on the first-party API with Bedrock as the fallback, or OpenAI ⇄ Claude. And a pinned provider with no credentials degrades to a deterministic local mock rather than crashing — which is also what makes the whole system demoable with no API keys.

## 4. One wire format, many providers (and a trick for Claude's JSON)

Everything downstream of the route speaks a single internal contract: OpenAI-compatible `chat.completion.chunk` SSE bytes. A cache replay, a mock stream, and a live Anthropic response are indistinguishable to the client — and to the middleware and cache, which is why adding a provider touches nothing else. Each adapter is one async generator:

```python
async def stream(self, request, response_id) -> AsyncIterator[bytes]:
    ...  # translate the provider's native events into shared SSE frames
```

The Anthropic adapter does real translation work — system prompts move to a top-level argument, usage shapes are remapped, typed SDK errors feed the shared backoff logic.

My favorite small detail lives in the **intent classifier**. Routing is heuristic by default (zero latency, zero cost), with an opt-in structured-output pass on a cheap model (Claude Haiku or GPT-4o-mini). OpenAI gets JSON mode; Claude gets **structured outputs** with the classifier's JSON schema, so even the `intent` enum is enforced by the API. (The first version prefilled the assistant turn with `{`, a trick current Claude models no longer accept; finding and fixing that was part of the release review.) The verdict validates straight into the same pydantic model the heuristic returns, and *any* failure (no keys, malformed JSON, a hallucinated intent) fails open to the heuristic. A misrouted request must never become a failed request; `/health` always tells you which strategy is live.

## 5. A code-execution agent that refuses to pretend

The `code_execution` route is where I made the most deliberate call. The easy demo is `eval()` — and it's a remote-code-execution vulnerability wearing a demo costume. The dishonest demo is an LLM *pretending* it ran your code.

Sentinel does neither. The sandbox parses input to an AST and walks it against a strict allowlist: numeric literals, arithmetic operators, and a fixed set of pure math functions. No names, no attribute access, no indexing, no comprehensions, no calls outside the whitelist — which structurally closes `__import__`, dunder-walk chains like `().__class__`, and every other classic escape. A node budget and an exponent cap stop `9**9**9` from wedging the event loop with a gigantic integer.

```python
if isinstance(node, ast.Call):
    if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
        raise UnsafeExpressionError("only whitelisted math functions may be called")
```

The test suite throws eight escape attempts at it — imports, dunder walks, `open()`, lambdas, comprehensions, runaway exponents — and expects every one to be rejected. And when a request falls outside the envelope, the agent says so plainly: *"Arbitrary code execution is intentionally not supported."* An honest boundary is a feature. (A real subprocess/container executor can later slot in behind the same one-line `run()` contract.)

Its sibling, the retrieval agent, follows the same pluggable pattern: a `Retriever` protocol with a deterministic keyword scorer as the default backend, returning grounded snippets **with cited sources and relevance scores**. Swapping in vector search is a one-line reassignment — the embedding stack already exists in the cache.

---

## Where it stands

Everything above is implemented and verified — 33 passing tests plus live HTTP smoke tests for each path:

- Streaming + non-streaming completion with live TTFT/token metrics
- Semantic cache: reworded-prompt hit, unrelated-prompt miss, end-to-end replay
- Retry → success, retry-exhaustion → fallback, credential-less graceful degrade
- Classifier fail-open on malformed JSON, out-of-schema intents, upstream errors
- Retrieval grounding with citations; sandbox computing `(2+3) * sqrt(16) = 20.0` while refusing `import os; os.system(...)`

Next on the roadmap: a CloudWatch EMF metrics sink with **per-tenant cost attribution** (turning the telemetry into a chargeback story), a live AWS smoke test for the Bedrock adapter, and cache-population validation under real load.

## What I'd want you to take away

The individual features aren't the point — gateways with caches exist. The point is the discipline connecting them:

- **Never block the stream.** Every subsystem was designed backward from that constraint.
- **Fail open, loudly.** Optional layers (cache, LLM classifier) degrade to working defaults, and `/health` reports what's actually active.
- **One contract per seam.** SSE bytes between components, `stream()` per provider, `run()` per agent, `Retriever` per backend. Every ambitious future version slots in without touching its neighbors.
- **Honest boundaries beat impressive fakes.** The sandbox that refuses arbitrary code is worth more than a demo that pretends to run it.

*Sentinel Gateway runs out of the box with no API keys: `uv run uvicorn src.main:app --reload`, then point any OpenAI-compatible client at `/v1/gateway/chat`. See [Design.md](Design.md) for the full living design document.*
