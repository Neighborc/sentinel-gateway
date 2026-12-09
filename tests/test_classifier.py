"""Intent classifier tests — heuristic + LLM pass with fail-open (offline)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from src.agents.classifier import (
    IntentClassification,
    IntentClassifier,
    heuristic_classify,
)
from src.schemas import ChatCompletionRequest, ChatMessage
from src.services.providers.base import Provider


def _request(text: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[ChatMessage(role="user", content=text)])


class FakeClassifierProvider(Provider):
    """Provider whose ``complete_json`` returns a scripted body (or raises)."""

    name = "fake"

    def __init__(self, *, returns: str | None = None, raises: bool = False) -> None:
        self._returns = returns
        self._raises = raises
        self.calls = 0

    def available(self) -> bool:
        return True

    def resolve_model(self, request: ChatCompletionRequest) -> str:
        return "fake"

    async def stream(  # pragma: no cover - unused by the classifier
        self, request: ChatCompletionRequest, response_id: str
    ) -> AsyncIterator[bytes]:
        yield b""

    async def complete_json(
        self, *, system: str, user: str, model: str, schema: dict | None = None
    ) -> str | None:
        self.calls += 1
        if self._raises:
            raise RuntimeError("upstream boom")
        return self._returns


def _classifier_with(provider: Provider) -> IntentClassifier:
    clf = IntentClassifier()  # test env has no keys → starts on the heuristic
    clf._provider = provider  # inject the LLM strategy
    clf._model = "cheap-model"
    return clf


def test_heuristic_covers_all_intents() -> None:
    assert heuristic_classify(_request("run this script")).intent == "code_execution"
    assert heuristic_classify(_request("look up the capital")).intent == "data_retrieval"
    assert heuristic_classify(_request("write me a poem")).intent == "passthrough"


def test_disabled_uses_heuristic() -> None:
    clf = IntentClassifier()  # CLASSIFIER_ENABLED defaults to false
    assert clf.uses_llm is False
    result = asyncio.run(clf.classify(_request("please compute 2+2")))
    assert result.intent == "code_execution"


def test_llm_verdict_is_used() -> None:
    provider = FakeClassifierProvider(
        returns='{"intent": "data_retrieval", "confidence": 0.91, "rationale": "lookup"}'
    )
    clf = _classifier_with(provider)
    assert clf.uses_llm is True

    result = asyncio.run(clf.classify(_request("tell me a joke")))
    assert provider.calls == 1
    assert result.intent == "data_retrieval"  # LLM overrode the heuristic
    assert isinstance(result, IntentClassification)
    assert result.confidence == 0.91


def test_llm_falls_back_on_malformed_json() -> None:
    provider = FakeClassifierProvider(returns="not json at all")
    clf = _classifier_with(provider)

    # "run" trips the code heuristic — proving we fell back rather than errored.
    result = asyncio.run(clf.classify(_request("run the numbers")))
    assert provider.calls == 1
    assert result.intent == "code_execution"


def test_llm_falls_back_on_upstream_error() -> None:
    provider = FakeClassifierProvider(raises=True)
    clf = _classifier_with(provider)

    result = asyncio.run(clf.classify(_request("what is the tallest mountain")))
    assert provider.calls == 1
    assert result.intent == "data_retrieval"  # heuristic served it, no exception


def test_llm_rejects_out_of_schema_intent() -> None:
    # A hallucinated intent value fails validation → fail open to heuristic.
    provider = FakeClassifierProvider(returns='{"intent": "delete_everything"}')
    clf = _classifier_with(provider)

    result = asyncio.run(clf.classify(_request("write me a poem")))
    assert result.intent == "passthrough"
