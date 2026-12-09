# Sentinel Gateway — Design

> A living design document. Each section has a **Status** marker so you can
> verify claims against the code and update them as the system evolves:
> ✅ implemented & verified · 🟡 scaffolded (typed, inert) · ⬜ planned.
>
> Last verified: 2026-07-13.

---

## 1. What this is and why it exists

Sentinel Gateway is an **async, streaming-aware proxy** that sits between your
applications and one or more upstream LLM providers. Every request flows through
a single endpoint (`POST /v1/gateway/chat`) that speaks the standard streaming
chat-completion shape, so existing OpenAI-compatible clients point at it with
only a base-URL change.

The value is in what it does *while* proxying, without ever blocking the token
stream to the client:

| Concern | What the gateway adds | Benefit |
|---|---|---|
| **Cost visibility** | Per-request token + latency capture (TTFT) | Real-time cost/latency analytics instead of guesswork |
| **Redundant spend** | Semantic cache on prompt embeddings | Identical/near-identical prompts skip the LLM entirely |
| **Routing** | Intent classification → specialized handlers | Cheap routing decisions stay off frontier models |
| **Reliability** | Retry + jittered backoff + graceful fallback | Upstream 429/5xx/outages degrade instead of failing |
| **Portability** | Provider abstraction behind one SSE contract | Swap or mix OpenAI, Claude, Bedrock without touching callers |

The design principle throughout: **the client always gets a clean SSE stream.**
Instrumentation, caching, routing, and fallback are transparent to the caller.

---

## 2. How it's used

**Run it** (streams from a local mock with no API key, so it works out of the box):

```bash
uv run uvicorn src.main:app --reload
```

**Call it** — same body an OpenAI client would send:

```bash
curl -N -X POST http://127.0.0.1:8000/v1/gateway/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"stream":true}'
```

Response is `text/event-stream` with OpenAI-shaped `chat.completion.chunk`
frames terminated by `data: [DONE]`. Set `"stream": false` and the gateway
aggregates the same internal stream into a single `chat.completion` object.

**Configure it** via env / `.env` (see `.env.example`). Everything has a safe
default; secrets are optional. Point `OPENAI_API_KEY` at a live upstream, or set
`CACHE_ENABLED=true` (with `QDRANT_URL=:memory:` for zero-infra local runs).

**Operate it** — `GET /health` reports active capabilities; structured JSON
metric/alert lines go to stdout (CloudWatch ingests them verbatim under ECS
Fargate).

---

## 3. Architecture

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
        │   Supervisor    │  classify intent (Pydantic) → route
        └───┬─────────┬───┘
   passthrough    specialized
            │         │
            │   DataRetrieval / CodeExecution sub-agents → Markdown
            │         │
        ┌───▼─────────▼───┐
        │  LLM Provider   │  retries + jittered backoff + fallback pool
        └────────┬────────┘
                 │
       OpenAI-compatible SSE bytes ──► (teed into cache.populate on miss)
```

### Component map

| File | Component | Status |
|---|---|---|
| `src/gateway/routes.py` | Core `POST /v1/gateway/chat`, SSE + non-stream aggregation, cache tee | ✅ |
| `src/gateway/middleware.py` | Pure-ASGI streaming metrics (TTFT, bytes, token sniffing) | ✅ |
| `src/services/llm_provider.py` | Resilient wrapper: jitter backoff, graceful fallback, provider selection | ✅ |
| `src/services/providers/` | Provider adapters: mock, OpenAI, Anthropic/Claude, Bedrock | ✅ (Bedrock 🟡 untested w/o AWS) |
| `src/services/sse.py` | Shared OpenAI-compatible SSE frame helpers | ✅ |
| `src/services/cache.py` | Semantic cache: fastembed + Qdrant, cosine ≥ 0.95 | ✅ |
| `src/agents/supervisor.py` | Intent classification → dispatch → Markdown synthesis | ✅ |
| `src/agents/classifier.py` | Heuristic + opt-in cheap-model structured-output routing | ✅ |
| `src/agents/sub_agents.py` | `DataRetrievalAgent` / `CodeExecutionAgent` | ✅ |
| `src/agents/retrieval.py` | Pluggable retriever (keyword default; swap for vector/DB) | ✅ |
| `src/agents/sandbox.py` | Safe AST arithmetic evaluator (no `eval`) | ✅ |
| `src/config.py` | Env-driven settings | ✅ |
| `src/observability.py` | Structured JSON / CloudWatch-style logging | ✅ |
| `src/schemas.py` | Shared OpenAI-compatible request/response models | ✅ |

### Key design decisions

- **Pure-ASGI metrics middleware, not `BaseHTTPMiddleware`.** Starlette's HTTP
  middleware buffers the response body, which would destroy TTFT accuracy. The
  middleware wraps the raw ASGI `send` callable, stamps `perf_counter()` on the
  first non-empty body chunk, tallies bytes, and cheaply sniffs token counts —
  always forwarding each chunk unmodified. Logging is handed to a background
  task so it never sits on the response hot path.
- **Fail-open everywhere in the cache.** A cache miss, a disabled cache, or any
  Qdrant/embedding error returns `None` — a cache problem can never break a
  request.
- **Retries apply only up to the first streamed chunk.** Once a token reaches
  the client the response is committed, so retry/backoff guards only the
  *opening* of the upstream stream. A mid-stream failure propagates (a partial
  response can't be un-sent); the **fallback pool engages only when the primary
  fails to open the stream** within the retry budget.
- **One SSE contract, many providers.** Everything downstream of the route
  emits OpenAI-compatible `chat.completion.chunk` bytes. A cache replay, a mock
  stream, and a live upstream are indistinguishable to the client — which is
  exactly what makes multi-provider support (§5) a matter of adding an adapter.

---

## 4. The semantic cache (how it saves money)

**Status: ✅ implemented & verified.**

Flow on each request:

1. Flatten the prompt and embed it with a lightweight local model
   (`fastembed`, default `BAAI/bge-small-en-v1.5`, run in a worker thread so the
   ONNX inference never blocks the event loop).
2. Query Qdrant for the nearest neighbour; accept a hit only when cosine
   similarity ≥ `CACHE_SIMILARITY_THRESHOLD` (0.95).
3. **Hit** → replay the stored answer as an SSE stream, LLM untouched.
   **Miss** → stream live from the provider while teeing the assistant text;
   after `[DONE]`, a background task upserts `{embedding → answer}` into Qdrant.

`QDRANT_URL=:memory:` runs an embedded vector store with no external server —
ideal for dev, demos, and tests.

**Verified behaviour:** with the cache enabled, a first request populates the
store; a second, *reworded* request ("Whats the capital of France?" vs the
original "What is the capital of France?") returns the **identical** cached
answer as a single replayed chunk — a semantic hit above threshold. Unrelated
prompts correctly miss. Covered by `tests/test_cache.py` (skips gracefully
offline).

---

## 5. Multi-provider support (OpenAI today, Claude next)

**Status: OpenAI ✅ · Anthropic/Claude ✅ · Bedrock 🟡 (adapter built; untested
without AWS credentials).**

The provider abstraction is now implemented under `src/services/providers/`. Each
provider is an **adapter** exposing `stream(request, response_id) -> AsyncIterator[bytes]`
that yields OpenAI-compatible SSE bytes; the resilient `LLMProvider` wrapper sits
above them and selects a primary + fallback (which may be different upstreams).
Adding a provider touches nothing in the route, middleware, cache, or supervisor.

Select via config: `PRIMARY_PROVIDER` / `FALLBACK_PROVIDER` ∈
`auto | openai | anthropic | bedrock | mock` (`auto` picks the first with
credentials, else mock). A pinned provider with no credentials **degrades to the
mock pool** rather than crashing — verified live.

### 5.1 The seam

```python
# src/services/llm_provider.py (today)
class LLMProvider:
    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[bytes]:
        ...  # yields OpenAI-compatible `data: {chunk}\n\n` frames
```

The design target is a small `Provider` protocol with concrete implementations
selected by config (`primary_provider = "openai" | "anthropic" | "bedrock"`),
each returning the same byte stream. The resilient wrapper (retries, backoff,
fallback) sits *above* the providers, so the **primary and fallback pools can be
different providers** — e.g. primary Claude on the first-party API, fallback
Claude on Amazon Bedrock, or an OpenAI ↔ Claude cross-provider fallback.

### 5.2 Claude (Anthropic) adapter — implemented

Built at `src/services/providers/anthropic_provider.py`. The sketch below matches
the implementation.


Claude speaks a different wire format from OpenAI (a `messages.stream()` event
stream, not OpenAI SSE), so the adapter's job is translation. Using the official
`anthropic` SDK's async streaming helper:

```python
# Sketch — src/services/providers/anthropic_provider.py (planned)
from anthropic import AsyncAnthropic

class AnthropicProvider:
    def __init__(self) -> None:
        self._client = AsyncAnthropic()  # reads ANTHROPIC_API_KEY / profile

    async def stream(self, request, *, model, response_id):
        system, messages = _split_system(request.messages)  # Anthropic takes
        # the system prompt as a top-level `system=` arg, not a message role
        async with self._client.messages.stream(
            model=model,                       # e.g. "claude-opus-5-5"
            max_tokens=request.max_tokens or 4096,
            system=system,
            messages=messages,
            thinking={"type": "adaptive"},     # let Claude decide depth
        ) as stream:
            async for text in stream.text_stream:
                yield sse_chunk(text, model=model, response_id=response_id)
            final = await stream.get_final_message()
        usage = {                              # Anthropic → OpenAI usage shape
            "prompt_tokens": final.usage.input_tokens,
            "completion_tokens": final.usage.output_tokens,
            "total_tokens": final.usage.input_tokens + final.usage.output_tokens,
        }
        yield sse_stop(model=model, response_id=response_id, usage=usage)
        yield SSE_DONE
```

The existing `sse_chunk` / `sse_stop` / `SSE_DONE` helpers already emit the
gateway's OpenAI-compatible frames, so the middleware's token sniffing and the
cache's stream-teeing keep working unchanged.

**Model IDs to wire in** (from the Claude API reference; defaults chosen for the
gateway's roles):

| Gateway role | Recommended Claude model | ID |
|---|---|---|
| Primary chat / synthesis | Claude Opus 5.5 | `claude-opus-5-5` |
| Balanced high-volume | Claude Sonnet 5.5 | `claude-sonnet-5-5` |
| Cheap routing / classification | Claude Haiku 5.5 | `claude-haiku-5-5` |

**Translation notes for the adapter** (the non-obvious parts):

- **System prompt** is a top-level `system=` argument on Anthropic, not a
  `{"role": "system"}` message — split it out of `messages`.
- **Streaming** uses `async with client.messages.stream(...)` and
  `stream.text_stream`; call `get_final_message()` for the authoritative usage
  and stop reason. Prefer streaming for anything with large output.
- **Thinking/effort:** default to `thinking={"type": "adaptive"}`; expose
  `output_config={"effort": ...}` as a config knob if you want cost control.
- **Stop reasons:** handle `stop_reason == "refusal"` (safety decline) — map it
  to a clean terminal chunk rather than a crash.
- **Errors:** the SDK raises typed exceptions (`RateLimitError`,
  `APIStatusError` with `.status_code`, `APIConnectionError`) — the resilient
  wrapper's retryable-status logic (429/500/503 + connection errors) already
  keys off `status_code`, so Claude slots into the existing backoff loop.

### 5.3 Bedrock fallback pool — design

For a "graceful degradation to a local/serverless backup" story, the fallback
pool can be Claude on **Amazon Bedrock** via the SDK's dedicated client, which
exposes the same `messages.stream()` surface:

```python
from anthropic import AnthropicBedrockMantle
client = AnthropicBedrockMantle(aws_region="us-east-1")
# Bedrock model IDs take an `anthropic.` prefix, e.g. "anthropic.claude-opus-5-5"
```

The adapter is the same as §5.2 with a different client construction and the
prefixed model ID — so a first-party ⇄ Bedrock fallback is a config choice, not
new code.

### 5.4 Smarter routing with a cheap model ✅

Implemented in `src/agents/classifier.py`. The Supervisor now delegates to an
`IntentClassifier` with two interchangeable strategies behind one return type:

- **Heuristic (default):** zero-latency keyword routing — no network, no cost.
- **Cheap-model LLM pass (opt-in, `CLASSIFIER_ENABLED=true`):** a *rapid*
  structured-output call to a small model (Claude Haiku 4.5 or GPT-4o-mini,
  auto-selected from available credentials; override with `CLASSIFIER_MODEL`).
  The JSON verdict is validated straight into `IntentClassification`, so the
  routing code is unchanged.

Two design points make this safe to leave on:

- **Structured output without brittle prompting.** OpenAI uses JSON mode
  (`response_format={"type": "json_object"}`); Claude uses **structured
  outputs** (`output_config.format` with the classifier's JSON schema, which
  also constrains `intent` to the three allowed values). An earlier version
  prefilled the assistant turn with `{`; current Claude models reject prefill,
  so it was replaced. Both land as a single-shot `complete_json` on the
  provider — the streaming providers gain one small non-streaming method rather
  than the classifier growing its own SDK clients.
- **Fail open.** Any failure — no credentials, malformed JSON, a hallucinated
  out-of-schema intent, or an upstream error — silently falls back to the
  heuristic. Misrouting a request must never become a *failed* request. `/health`
  reports `classifier: "llm" | "heuristic"` so the active strategy is visible.

This keeps frontier models off trivial routing decisions, which is the
Supervisor's whole reason to exist.

### 5.5 Sub-agents: grounded retrieval + a safe compute sandbox ✅

The two specialized routes are now working handlers, not stubs — each still
honors the one-line contract (`async run(request) -> Markdown`), so routing and
synthesis are untouched.

- **DataRetrievalAgent** (`src/agents/retrieval.py`) retrieves through a
  pluggable `Retriever` and returns grounded snippets **with cited sources and
  relevance scores**. The default `KeywordRetriever` scores term overlap (TF +
  query-coverage) over a small in-process corpus — deterministic and offline, so
  the path is testable in CI. Going semantic is a swap: implement `Retriever`
  against Qdrant + fastembed (the embedding stack already exists in
  `services/cache.py`) and reassign the module-level `retriever`; the agent
  doesn't change.
- **CodeExecutionAgent** (`src/agents/sandbox.py`) interprets `code_execution` as
  its common real meaning — *evaluate this expression* — and does so through a
  **safe AST walker that never calls `eval`**. Only numeric literals, arithmetic
  operators, and a fixed set of pure math functions/constants are allowed; names,
  attribute access, indexing, comprehensions, and non-whitelisted calls are
  rejected, which closes `__import__`, dunder-walk, and similar escapes. A node
  budget and exponent cap stop `9**9**9`-style resource blowups. Anything outside
  the envelope returns an **honest boundary message** rather than pretending to
  run arbitrary code — a deliberate security posture, not a limitation to paper
  over. A real sandboxed executor (subprocess/container with seccomp, rlimits,
  no network) can later slot in behind the same `run()` contract.

---

## 6. What's verified vs. planned

**Verified working** (`uv run pytest -q` → 33 passed; live `uvicorn` smoke):

- ✅ SSE streaming endpoint + non-stream aggregation
- ✅ Live TTFT / byte / token metrics (`status:200, ttft_ms:~4, tokens:{...}`)
- ✅ Provider abstraction: retry→success, retry-exhaustion→fallback (unit tests),
  `auto` selection, pinned-provider-without-credentials → mock degrade (live)
- ✅ Semantic cache: real embeddings, in-memory Qdrant, reworded-prompt hit,
  unrelated-prompt miss, end-to-end HTTP cache replay
- ✅ Supervisor intent routing (passthrough / data_retrieval / code_execution)
- ✅ Intent classifier: heuristic + cheap-model LLM pass, with fail-open on bad
  JSON, out-of-schema intent, and upstream error (unit tests); enabled-without-
  credentials degrades to heuristic (live)
- ✅ DataRetrievalAgent: keyword retriever ranks + grounds with cited sources;
  empty-corpus fallback (unit tests + live HTTP)
- ✅ CodeExecutionAgent: safe sandbox computes real expressions and **rejects 8
  escape/abuse cases** (`__import__`, dunder walk, non-whitelisted calls, unknown
  names, runaway exponent, comprehension, lambda, conditional) — unit tests +
  live HTTP refusal of `import os; os.system(...)`

**Roadmap / open items** (check off as you build):

- [x] Anthropic/Claude provider adapter (§5.2) + `PRIMARY_PROVIDER` config switch
- [x] Bedrock provider (§5.3) — adapter built; needs a live AWS smoke test
- [x] LLM-backed structured-output intent classifier (§5.4)
- [x] Real `DataRetrievalAgent` (pluggable retrieval) and safe `CodeExecutionAgent`
  sandbox (§5.5) — swap in vector retrieval / a container executor as backends
- [ ] Cache population under real load (currently tee'd; validate at scale)
- [ ] CloudWatch EMF / `put_log_events` sink behind `emit_metrics`
- [ ] Per-tenant cost attribution on the metrics record

---

## 7. Update log

> Append dated notes here as the design changes, so this file stays the source
> of truth rather than drifting from the code.

- **2026-07-13** — Initial design. Core streaming path, metrics middleware,
  resilient provider, and semantic cache implemented and verified.
- **2026-07-13** — Multi-provider abstraction built (`src/services/providers/`):
  mock, OpenAI, Anthropic/Claude, and Bedrock adapters behind a `Provider`
  interface, with `PRIMARY_PROVIDER`/`FALLBACK_PROVIDER` selection and a
  provider-agnostic resilient wrapper. 10 tests pass; live-verified graceful
  degrade. Bedrock adapter awaits an AWS smoke test. LLM-backed routing (§5.4)
  and real sub-agents still open.
- **2026-07-14** — LLM-backed intent classifier (§5.4) shipped. Extracted routing
  into `src/agents/classifier.py` with a heuristic + opt-in cheap-model strategy
  (`CLASSIFIER_ENABLED`/`CLASSIFIER_MODEL`), both returning `IntentClassification`.
  Added a single-shot `complete_json` to the provider layer (OpenAI JSON mode;
  Claude `{`-prefill, since replaced by structured outputs). Fails open to the heuristic on any error; `/health` shows
  the active strategy. 16 tests pass; live-verified enabled-without-keys degrade.
  Real sub-agents and the Bedrock AWS smoke test remain open.
- **2026-07-14** — Sub-agents made real (§5.5). `DataRetrievalAgent` now grounds
  answers via a pluggable `Retriever` (`src/agents/retrieval.py`; deterministic
  keyword default over a seed corpus) with cited sources; `CodeExecutionAgent`
  evaluates arithmetic through a safe, no-`eval` AST sandbox
  (`src/agents/sandbox.py`) with a node budget + exponent cap, refusing arbitrary
  code at an honest boundary. 33 tests pass (incl. 8 sandbox-escape rejections);
  live HTTP verified for both routes. Bedrock AWS smoke test and metrics sinks
  (CloudWatch EMF, per-tenant cost) remain open.
