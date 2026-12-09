# Sentinel Gateway

An async, streaming-aware LLM proxy. It sits in front of upstream model
providers and adds cost/latency instrumentation, a semantic cache, intent-based
routing, and provider fallback — while preserving native SSE streaming to the
client.

![Sentinel Gateway demo — streaming, semantic cache hit, grounded retrieval, safe sandbox](assets/demo.gif)

## Layout

```
src/
  main.py              FastAPI app: lifespan + middleware + router wiring
  config.py            Env-driven settings (pydantic-settings)
  observability.py     Structured JSON / CloudWatch-style logging
  schemas.py           Shared OpenAI-compatible request/response models
  gateway/
    routes.py          POST /v1/gateway/chat  (the core streaming endpoint)
    middleware.py      Pure-ASGI streaming metrics: TTFT, bytes, token sniffing
  services/
    llm_provider.py    Resilient wrapper: jitter backoff + graceful fallback
    sse.py             Shared OpenAI-compatible SSE frame helpers
    cache.py           Semantic cache (Qdrant + embeddings) — inert until enabled
    providers/         Provider adapters: mock, OpenAI, Anthropic/Claude, Bedrock
  agents/
    supervisor.py      Intent dispatch + Markdown synthesis
    classifier.py      Heuristic + opt-in cheap-model structured-output routing
    sub_agents.py      DataRetrievalAgent / CodeExecutionAgent
    retrieval.py       Pluggable retriever (deterministic keyword default)
    sandbox.py         Safe AST arithmetic evaluator (no eval)
tests/                 34 tests, all runnable offline with no credentials
```

## Run

```bash
uv run uvicorn src.main:app --reload
```

With no provider key set (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or Bedrock),
the gateway streams from a deterministic local mock, so it runs out of the box. See `.env.example` for configuration.

```bash
# stream a completion
curl -N -X POST http://127.0.0.1:8000/v1/gateway/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"stream":true}'
```

## Demo

One command walks the four showcase behaviors — live SSE streaming, a semantic
cache hit on a *reworded* prompt (on a laptop: 1 chunk in ~5–15 ms vs 17 chunks in ~300 ms from the mock),
intent routing to grounded retrieval with cited sources, and the safe compute
sandbox evaluating real math while refusing `import os; os.system(...)`:

```bash
uv run python demo.py
```

Runs entirely locally: mock provider (zero credentials, zero spend) with the
semantic cache on an in-memory Qdrant. The first run downloads a ~30 MB local
embedding model; after that it's fully offline.

## Test

```bash
uv run pytest -q    # 34 tests, offline, no credentials; CI runs Python 3.12 and 3.14
```

## Status

The full request path — **cache → supervisor → resilient provider → SSE** — is
implemented and verified (34 tests + live smoke): streaming with TTFT/token
metrics, semantic cache (Qdrant + fastembed, cosine ≥ 0.95), multi-provider
adapters (OpenAI, Anthropic/Claude, Bedrock) with cross-provider fallback, an
opt-in cheap-model intent classifier that fails open to the heuristic, grounded
retrieval with cited sources, and a safe no-`eval` arithmetic sandbox.

Remaining roadmap: CloudWatch EMF metrics sink + per-tenant cost attribution,
a live AWS smoke test for Bedrock, cache-population validation under load.

## Limitations

- The mock provider makes the demo and tests deterministic. Provider selection,
  retry/fallback, message conversion and the Claude structured-output request
  are unit-tested; live calls to OpenAI, Anthropic and Bedrock need keys and are
  not in the suite (Bedrock has not had a live AWS smoke test yet).
- Cache latency numbers come from the local demo (in-memory Qdrant), not a load test.
- The code sandbox only evaluates arithmetic expressions; it is a safety boundary,
  not a general code runner.

## License and contact

MIT (see [LICENSE](LICENSE)). Chris Neighbor —
[github.com/Neighborc](https://github.com/Neighborc) ·
[linkedin.com/in/chrisneighbor](https://www.linkedin.com/in/chrisneighbor/)

See **[Design.md](Design.md)** for the architecture and verified-vs-planned
status, and **[PORTFOLIO.md](PORTFOLIO.md)** for a narrative write-up of the
design decisions.
