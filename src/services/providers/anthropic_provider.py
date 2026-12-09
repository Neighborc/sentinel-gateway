"""Anthropic (Claude) provider adapter.

Translates Claude's ``messages.stream()`` event stream into the gateway's
OpenAI-compatible SSE frames. The system prompt is lifted to Claude's top-level
``system=`` argument (Claude has no ``system`` message role), and Claude's usage
is mapped back to the OpenAI ``prompt/completion/total_tokens`` shape.

``BedrockAnthropicProvider`` reuses the same streaming logic against Amazon
Bedrock via the Mantle client (model ids carry an ``anthropic.`` prefix), making
a first-party ⇄ Bedrock fallback a configuration choice rather than new code.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from src.config import settings
from src.schemas import ChatCompletionRequest, ChatMessage
from src.services.providers.base import RETRYABLE_STATUS, Provider
from src.services.sse import SSE_DONE, sse_chunk, sse_stop

try:
    import anthropic
    from anthropic import AsyncAnthropic
except Exception:  # pragma: no cover - defensive
    anthropic = None  # type: ignore[assignment]
    AsyncAnthropic = None  # type: ignore[assignment]

try:
    from anthropic import AsyncAnthropicBedrockMantle
except Exception:  # pragma: no cover - depends on SDK/AWS extras
    AsyncAnthropicBedrockMantle = None  # type: ignore[assignment]


def _split_system(messages: list[ChatMessage]) -> tuple[str | None, list[dict]]:
    """Separate system text from the turn list for Claude's message shape.

    System messages are concatenated into the top-level ``system`` string; every
    other role is passed through as ``user``/``assistant`` (``tool`` is coerced
    to ``user`` so nothing is silently dropped).
    """
    system_parts: list[str] = []
    turns: list[dict] = []
    for message in messages:
        if message.role == "system":
            system_parts.append(message.content)
        else:
            role = "assistant" if message.role == "assistant" else "user"
            turns.append({"role": role, "content": message.content})
    system = "\n\n".join(system_parts) if system_parts else None
    return system, turns


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self) -> None:
        self._client = self._build_client()
        self._model = settings.anthropic_model

    def _build_client(self):
        if not settings.anthropic_api_key or AsyncAnthropic is None:
            return None
        return AsyncAnthropic(api_key=settings.anthropic_api_key)

    def available(self) -> bool:
        return self._client is not None

    def resolve_model(self, request: ChatCompletionRequest) -> str:
        return request.model or self._model

    async def stream(
        self, request: ChatCompletionRequest, response_id: str
    ) -> AsyncIterator[bytes]:
        assert self._client is not None
        model = self.resolve_model(request)
        system, turns = _split_system(request.messages)

        kwargs: dict = {
            "model": model,
            "max_tokens": request.max_tokens or 4096,  # Anthropic requires it
            "messages": turns,
        }
        if system is not None:
            kwargs["system"] = system
        if settings.anthropic_adaptive_thinking:
            # Explicit opt-in. Note: current Opus/Sonnet models run adaptive
            # thinking even when this is omitted; lower `effort` to cut latency.
            kwargs["thinking"] = {"type": "adaptive"}

        # Entering the context manager opens the stream — retryable failures
        # surface here, before any chunk is yielded.
        async with self._client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                if text:
                    yield sse_chunk(text, model=model, response_id=response_id)
            final = await stream.get_final_message()

        if final.stop_reason == "refusal":
            yield sse_chunk(
                "[refusal] The model declined to respond to this request.",
                model=model,
                response_id=response_id,
            )

        usage = {
            "prompt_tokens": final.usage.input_tokens,
            "completion_tokens": final.usage.output_tokens,
            "total_tokens": final.usage.input_tokens + final.usage.output_tokens,
        }
        yield sse_stop(model=model, response_id=response_id, usage=usage)
        yield SSE_DONE

    def is_retryable(self, exc: Exception) -> bool:
        if getattr(exc, "status_code", None) in RETRYABLE_STATUS:
            return True
        if anthropic is not None and isinstance(
            exc, (anthropic.APIConnectionError, anthropic.APITimeoutError)
        ):
            return True
        return False

    async def complete_json(
        self, *, system: str, user: str, model: str, schema: dict | None = None
    ) -> str | None:
        if self._client is None:
            return None
        # Structured outputs constrain the reply to the caller's JSON schema.
        # (Assistant prefill and non-default temperature both return 400 on
        # current Claude models, so neither is used here.)
        kwargs: dict = {
            "model": model,
            "max_tokens": 1024,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": schema}
            }
        msg = await self._client.messages.create(**kwargs)
        text = "".join(
            block.text
            for block in msg.content
            if getattr(block, "type", None) == "text"
        )
        return text or None


class BedrockAnthropicProvider(AnthropicProvider):
    """Claude on Amazon Bedrock — the secondary/backup pool."""

    name = "bedrock"

    def __init__(self) -> None:
        super().__init__()
        self._model = settings.bedrock_model  # e.g. "anthropic.claude-opus-5-5"

    def _build_client(self):
        if AsyncAnthropicBedrockMantle is None:
            return None
        try:
            # Auth resolves from the standard AWS credential chain.
            return AsyncAnthropicBedrockMantle(aws_region=settings.bedrock_region)
        except Exception:  # pragma: no cover - missing AWS config
            return None
