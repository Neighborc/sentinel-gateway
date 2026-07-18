---
name: llm-streaming-gateway
description: >-
  Build an async, streaming-aware LLM gateway/proxy in Python (FastAPI/ASGI):
  Server-Sent Events pass-through, pure-ASGI metrics (Time-to-First-Token, token
  counts), a semantic cache, intent routing, and provider retry/backoff +
  fallback — all while never buffering the client's token stream. Use when
  building or extending an LLM proxy, an "AI gateway", a streaming chat-completions
  endpoint, TTFT/cost instrumentation, a semantic/prompt cache, or a
  multi-provider fallback layer (OpenAI, Anthropic/Claude, Bedrock).
---

# Async streaming LLM gateway

A reusable blueprint for a proxy that sits in front of one or more LLM providers
and adds instrumentation, caching, routing, and resiliency **without blocking the
SSE stream to the client**. Generalized from a working implementation; adapt the
snippets to the project.

> **Scope note:** this skill lives in a project's `.claude/skills/`. Promote it to
> `~/.claude/skills/` once it's proven across more than one project.

## Guiding principle

The client always receives a clean Server-Sent Events stream. Metrics, caching,
routing, and fallback are transparent. Everything downstream of the route emits
**one wire format** (OpenAI-compatible `chat.completion.chunk` frames), so a cache
replay, a mock stream, and a live upstream are indistinguishable to the caller —
which is what makes multi-provider support a matter of adding an adapter.

## The pipeline

```
client ─▶ StreamingMetricsMiddleware (pure ASGI: TTFT, bytes, tokens)
       ─▶ POST /v1/gateway/chat
       ─▶ Semantic cache  ──hit──▶ replay stored answer as SSE (skip LLM)
       ─▶ Supervisor (classify intent → route)
       ─▶ LLM provider (retry + jittered backoff + fallback pool)
       ─▶ OpenAI-compatible SSE bytes (tee'd into cache.populate on a miss)
```

Suggested layout: `gateway/{routes,middleware}.py`, `services/{llm_provider,cache}.py`,
`agents/{supervisor,sub_agents}.py`, plus `config.py`, `observability.py`, `schemas.py`.

## Recipes

### 1. SSE frame helpers (the shared contract)

Emit OpenAI-shaped chunks so any client and all internal producers agree:

```python
def sse_chunk(content, *, model, response_id):
    payload = {"id": response_id, "object": "chat.completion.chunk",
               "created": int(time.time()), "model": model,
               "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}
    return f"data: {json.dumps(payload)}\n\n".encode()

def sse_stop(*, model, response_id, usage=None):
    payload = {"id": response_id, "object": "chat.completion.chunk",
               "created": int(time.time()), "model": model,
               "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    if usage is not None:
        payload["usage"] = usage
    return f"data: {json.dumps(payload)}\n\n".encode()

SSE_DONE = b"data: [DONE]\n\n"
```

### 2. Streaming metrics middleware — PURE ASGI, not BaseHTTPMiddleware

`BaseHTTPMiddleware` buffers the response body, which destroys TTFT accuracy.
Wrap the raw ASGI `send`, stamp `perf_counter()` on the first **non-empty** body
chunk, tally bytes, sniff tokens, and **always forward chunks unmodified**. Log
via a background task so it never sits on the hot path.

```python
class StreamingMetricsMiddleware:
    def __init__(self, app): self.app = app
    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = time.perf_counter(); state = {"ttft_ms": None, "bytes": 0, "tokens": {}}
        async def instrumented_send(message):
            if message["type"] == "http.response.body":
                body = message.get("body", b"")
                if body:
                    if state["ttft_ms"] is None:
                        state["ttft_ms"] = (time.perf_counter() - started) * 1000
                    state["bytes"] += len(body)
                    _sniff_tokens(body, state["tokens"])   # regex over SSE bytes; never mutate
            await send(message)                            # forward unmodified
        try:
            await self.app(scope, receive, instrumented_send)   # NOTE arg order: scope, receive, send
        finally:
            task = asyncio.create_task(emit_metrics(dict(state)))
            _background_tasks.add(task); task.add_done_callback(_background_tasks.discard)  # keep a ref
```

Token sniffing: a cheap regex like `rb'"(prompt_tokens|completion_tokens|total_tokens)"\s*:\s*(\d+)'`
over each chunk, falling back to a JSON parse only when `b'"usage"'` appears. Never
raise, never mutate.

### 3. Resilient wrapper — provider-agnostic, retry only up to the first chunk

Make each provider an async generator `stream(request, response_id)` yielding SSE
bytes. The resilient wrapper drives retries **by pulling the first item** of that
generator: a failure on the first `__anext__()` is a stream-open failure and is
retryable; once a chunk is yielded the response is committed to the client and
cannot be retried or swapped (a mid-stream failure propagates). This works
uniformly across providers — including SDKs whose stream is an `async with`
context manager — because the generator body holds the context open across
yields. Retry on 429/500/503 + connection/timeout errors with **full-jitter**
backoff.

```python
async def _stream_with_retries(self, provider, request, response_id):
    last = None
    for attempt in range(1, self.max_retries + 1):
        gen = provider.stream(request, response_id)          # fresh attempt
        try:
            first = await gen.__anext__()                    # open + first token
        except StopAsyncIteration:
            return                                           # empty but successful
        except Exception as exc:
            await gen.aclose()
            if not provider.is_retryable(exc): raise
            last = exc
            if attempt < self.max_retries:
                ceiling = min(self.backoff_max, self.backoff_base * 2**(attempt-1))
                await asyncio.sleep(random.uniform(0, ceiling))   # full jitter
            continue
        yield first                                          # committed — no retries
        async for chunk in gen:                              # mid-stream errors propagate
            yield chunk
        return
    raise ProviderExhaustedError(last)                       # → caller falls back
```

Wrap the primary in `try/except ProviderExhaustedError` and stream from a
**fallback pool** — which can be a *different provider* (secondary API, Bedrock,
or a deterministic mock). `is_retryable` lives on each provider so OpenAI checks
`openai.*` errors and Anthropic checks `anthropic.*`, both keying off
`exc.status_code`. Ship a **mock provider** (always available) so the gateway
runs with zero credentials; select primary/fallback by config with an `auto`
sentinel that picks the first provider with credentials, else mock.

### 4. Route — cache → route → stream, teeing text into the cache

```python
async def event_source():
    cached = await cache.lookup(prompt)
    if cached is not None:
        async for c in cache.replay_as_stream(cached, ...): yield c
        return
    collected = []
    async for chunk in supervisor.handle(request):
        collected.append(_delta_text(chunk)); yield chunk      # tee assistant text
    text = "".join(collected)
    if text:
        t = asyncio.create_task(cache.populate(prompt, text))  # background, keep ref
        _cache_tasks.add(t); t.add_done_callback(_cache_tasks.discard)

return StreamingResponse(event_source(), media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
```

Honor `stream: false` by draining the same `event_source()` into one
`chat.completion` object (parse `delta.content` out of each `data:` line).

### 5. Semantic cache — fastembed + Qdrant, fail-open

Embed the prompt with a lightweight local model in a worker thread (ONNX is
CPU-bound — never block the loop), ANN-search Qdrant, accept a hit only at cosine
`>= threshold` (0.95 is a good default). Every backend error returns a miss — a
cache problem must never break a request. `QDRANT_URL=":memory:"` runs embedded
with no server (great for dev/tests).

```python
vector = await asyncio.to_thread(self._embed_sync, prompt)     # off the event loop
resp = await client.query_points(collection, query=vector, limit=1,
                                 with_payload=True, score_threshold=self._threshold)
if resp.points and resp.points[0].score >= self._threshold:
    return resp.points[0].payload["text"]
return None                                                     # fail-open on any error
```

Replay a hit through the same `sse_chunk`/`sse_stop`/`SSE_DONE` helpers so it's
indistinguishable from a live completion.

### 6. Intent routing (the Supervisor)

Classify intent into a Pydantic model, then dispatch: `passthrough` streams
straight from the provider; specialized intents call a sub-agent and synthesize
Markdown. Ship **two interchangeable strategies behind one return type** — a
keyword heuristic (zero-latency default) and an opt-in cheap-model
structured-output pass — so the routing code never changes and frontier models
stay off trivial decisions.

Give providers **one small non-streaming method** for the classification call
rather than letting the classifier grow its own SDK clients — the streaming
providers already hold the credentials and retry logic:

```python
async def complete_json(self, *, system, user, model) -> str | None:
    # OpenAI: response_format={"type": "json_object"}, stream=False → guaranteed JSON
    # Claude: no JSON mode — PREFILL the assistant turn with "{" to force a JSON
    #   object body, then re-attach the brace:
    #     messages=[{"role":"user","content":user},{"role":"assistant","content":"{"}]
    #     return "{" + "".join(b.text for b in msg.content if b.type == "text")
    # base default returns None ("unsupported") so callers can fail open.
```

**Fail open, always.** Wrap the LLM pass so that no credentials, malformed JSON,
a hallucinated out-of-schema intent (`ValidationError`), or any upstream error
falls back to the heuristic — misrouting a request must never become a *failed*
request. Auto-select a cheap model from available creds (Haiku / mini), let
`CLASSIFIER_MODEL` override, and surface the active strategy on `/health`
(`"llm"` vs `"heuristic"`).

### 7. Sub-agents behind a one-line contract

Keep the specialized routes to a single async method — `run(request) -> Markdown`
— so backends can deepen without touching routing/synthesis. Two that recur:

- **Grounded retrieval:** put a `Retriever` protocol (`search(query, k) ->
  [doc]`) in front of the agent; ship a **deterministic keyword/TF retriever over
  an in-process corpus** as the default so the path is real *and* offline-testable
  in CI, then swap in a vector/DB/web backend (reuse the cache's embedding stack)
  without changing the agent. Return snippets **with cited sources**, not a bare
  answer.
- **Code execution → a safe expression sandbox, never `eval`.** Interpret the
  common case (compute/calculate) as evaluating an expression, and walk the AST
  against a strict allowlist — numeric literals, arithmetic operators, and a fixed
  set of pure math functions/constants only. Reject `Name`/`Attribute`/`Call`
  outside the allowlist (this is what closes `__import__`, dunder walks, and
  arbitrary calls), and bound it with a **node budget + exponent cap** so
  `9**9**9` can't wedge the loop. Outside the envelope, return an **honest
  boundary message** — don't pretend to run arbitrary code. A real container
  executor (subprocess, seccomp, rlimits, no network) can slot in behind the same
  `run()` later.

```python
def safe_eval(expr: str) -> float:          # AST walk, allowlist only
    tree = ast.parse(expr, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES: raise UnsafeExpressionError(...)
    return _eval(tree.body)                  # BinOp/UnaryOp/whitelisted Call/const
    # Pow: reject when abs(exponent) > MAX_EXPONENT; no Name/Attribute/Subscript
```

## Multi-provider

Keep one method — `provider.stream(request) -> AsyncIterator[bytes]` yielding the
SSE frames above — and make each provider an **adapter** that translates its
native stream into those frames. The resilient wrapper sits *above* providers, so
primary and fallback can be different providers (e.g. first-party ⇄ Bedrock, or
OpenAI ⇄ Claude).

- **Anthropic/Claude:** use `AsyncAnthropic().messages.stream(...)` and
  `stream.text_stream`; the system prompt is a top-level `system=` arg (not a
  message role); map `final.usage.{input,output}_tokens` to OpenAI usage; handle
  `stop_reason == "refusal"`. The SDK's typed errors expose `.status_code`, so
  they slot into the retryable-status logic above. **Consult the `claude-api`
  skill for current model IDs and exact SDK syntax — don't guess.**
- **Bedrock fallback:** `AnthropicBedrockMantle(aws_region=...)`, model IDs
  prefixed `anthropic.` — same `messages.stream()` surface.

## Gotchas (learned the hard way)

- **ASGI arg order is `(scope, receive, send)`.** Swapping `receive`/`send` yields
  a cryptic `receive() takes 0 positional arguments but 1 was given`.
- **Keep strong references to fire-and-forget tasks** (`_background_tasks` set +
  `add_done_callback(discard)`), or the loop may GC them before they run.
- **Anti-buffering headers on the SSE response** (`Cache-Control: no-cache`,
  `X-Accel-Buffering: no`) or proxies/LBs will defeat streaming.
- **Config with `pydantic-settings`**, safe defaults, optional secrets; fall back
  to a mock provider / disabled cache so `uvicorn ...` runs with zero config.

## Testing

- FastAPI `TestClient` smoke tests: `/health`, an SSE POST (assert
  `text/event-stream`, `data:`, `[DONE]`), the non-streaming aggregation, and one
  routed intent.
- Cache tests against in-memory Qdrant that **skip gracefully** if the embedding
  model can't be downloaded (offline CI), so the suite stays green.
- Verify live too: boot `uvicorn`, `curl -N` the endpoint, and confirm the metric
  line shows a real `ttft_ms`, byte count, and token usage.
