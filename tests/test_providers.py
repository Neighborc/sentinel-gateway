"""Provider abstraction + resilient wrapper tests (deterministic, offline)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from src.schemas import ChatCompletionRequest, ChatMessage
from src.services.llm_provider import LLMProvider
from src.services.providers import build_provider, select_primary
from src.services.providers.anthropic_provider import (
    AnthropicProvider,
    _split_system,
)
from src.services.providers.base import Provider
from src.services.providers.mock_provider import MockProvider
from src.services.providers.openai_provider import OpenAIProvider
from src.services.sse import SSE_DONE, sse_chunk


class UpstreamError(Exception):
    """Exception carrying an HTTP status, like the SDK status errors."""

    def __init__(self, status: int) -> None:
        self.status_code = status


class FlakyProvider(Provider):
    """Fails with a retryable error for the first ``fail_times`` opens."""

    name = "flaky"

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.calls = 0

    def available(self) -> bool:
        return True

    def resolve_model(self, request: ChatCompletionRequest) -> str:
        return "flaky"

    async def stream(
        self, request: ChatCompletionRequest, response_id: str
    ) -> AsyncIterator[bytes]:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise UpstreamError(503)
        yield sse_chunk("ok", model="flaky", response_id=response_id)
        yield SSE_DONE


class OkProvider(Provider):
    name = "ok"

    def available(self) -> bool:
        return True

    def resolve_model(self, request: ChatCompletionRequest) -> str:
        return "ok"

    async def stream(
        self, request: ChatCompletionRequest, response_id: str
    ) -> AsyncIterator[bytes]:
        yield sse_chunk("FALLBACK", model="ok", response_id=response_id)
        yield SSE_DONE


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")])


async def _collect(agen: AsyncIterator[bytes]) -> bytes:
    out = b""
    async for chunk in agen:
        out += chunk
    return out


def test_retries_then_succeeds() -> None:
    wrapper = LLMProvider()
    primary = FlakyProvider(fail_times=2)  # succeeds on the 3rd open
    wrapper.primary = primary

    out = asyncio.run(_collect(wrapper.stream(_request())))
    assert b"ok" in out
    assert primary.calls == 3  # 2 failures + 1 success, within max_retries=3


def test_falls_back_when_primary_exhausted() -> None:
    wrapper = LLMProvider()
    primary = FlakyProvider(fail_times=99)  # never opens
    wrapper.primary = primary
    wrapper.fallback = OkProvider()

    out = asyncio.run(_collect(wrapper.stream(_request())))
    assert b"FALLBACK" in out  # fallback pool served the response
    assert primary.calls == 3  # exhausted the retry budget first


def test_auto_selection_degrades_to_mock_without_credentials() -> None:
    # Test env has no provider keys, so "auto" resolves to the mock pool.
    assert select_primary().name == "mock"
    assert isinstance(build_provider("openai"), OpenAIProvider)
    assert isinstance(build_provider("anthropic"), AnthropicProvider)
    assert isinstance(build_provider("nonsense"), MockProvider)


def test_anthropic_split_system() -> None:
    system, turns = _split_system(
        [
            ChatMessage(role="system", content="be terse"),
            ChatMessage(role="user", content="hello"),
            ChatMessage(role="assistant", content="hi"),
            ChatMessage(role="tool", content="result"),
        ]
    )
    assert system == "be terse"
    assert turns == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "result"},  # tool coerced to user
    ]


def test_anthropic_complete_json_uses_structured_outputs() -> None:
    """Claude path sends the schema via output_config: no prefill, no temperature."""
    from types import SimpleNamespace

    captured: dict = {}

    class _Messages:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text='{"intent": "passthrough"}')]
            )

    provider = AnthropicProvider()
    provider._client = SimpleNamespace(messages=_Messages())
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    out = asyncio.run(
        provider.complete_json(system="s", user="u", model="m", schema=schema)
    )
    assert out == '{"intent": "passthrough"}'
    assert captured["output_config"] == {
        "format": {"type": "json_schema", "schema": schema}
    }
    assert "temperature" not in captured
    assert all(m["role"] != "assistant" for m in captured["messages"])
