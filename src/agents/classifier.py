"""Intent classification for the Supervisor (Component #3, spec §5.4).

Two interchangeable strategies behind one return type:

  * a **zero-latency keyword heuristic** (the default), and
  * a **cheap structured-output LLM pass** (opt-in via ``CLASSIFIER_ENABLED``)
    that asks a small model (Claude Haiku / GPT-4o-mini) for a JSON verdict and
    validates it straight into :class:`IntentClassification`.

Both return the same model, so routing code never changes. The LLM path is
wrapped so that *any* failure — no credentials, malformed JSON, an upstream
error — silently falls back to the heuristic: misrouting a request must never
turn into a failed request.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src.config import settings
from src.schemas import ChatCompletionRequest
from src.services.providers.anthropic_provider import AnthropicProvider
from src.services.providers.base import Provider
from src.services.providers.openai_provider import OpenAIProvider

Intent = Literal["passthrough", "data_retrieval", "code_execution"]


class IntentClassification(BaseModel):
    """Validated output of the rapid classification pass."""

    intent: Intent = "passthrough"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str = ""


# --- Heuristic strategy ---------------------------------------------------

_RETRIEVAL_HINTS = ("look up", "search", "retrieve", "find", "who", "what is", "when")
_CODE_HINTS = ("run", "execute", "compute", "calculate", "```", "def ", "script")


def heuristic_classify(request: ChatCompletionRequest) -> IntentClassification:
    """Fast keyword routing — no network, no cost, always available."""
    text = request.last_user_message().lower()
    if any(h in text for h in _CODE_HINTS):
        return IntentClassification(
            intent="code_execution", confidence=0.7, rationale="code keywords"
        )
    if any(h in text for h in _RETRIEVAL_HINTS):
        return IntentClassification(
            intent="data_retrieval", confidence=0.6, rationale="retrieval keywords"
        )
    return IntentClassification(
        intent="passthrough", confidence=0.8, rationale="conversational"
    )


# --- LLM strategy ---------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a routing classifier for an LLM gateway. Read the user's latest "
    "message and decide which handler should serve it. Respond with a single "
    "JSON object and nothing else, matching this schema:\n"
    '{"intent": "passthrough" | "data_retrieval" | "code_execution", '
    '"confidence": number between 0 and 1, "rationale": short string}\n\n'
    "Definitions:\n"
    "- passthrough: an ordinary conversational or generative request the model "
    "can answer directly.\n"
    "- data_retrieval: needs external facts, lookup, search, or grounding in a "
    "knowledge base/database.\n"
    "- code_execution: asks to run, execute, or compute something via code."
)

# Cheap default model per provider when CLASSIFIER_MODEL is unset. Routing is a
# trivial task — keep frontier models off it.
# JSON schema for the classifier reply (used by providers with structured
# outputs; others rely on the prompt + JSON mode).
_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {
            "type": "string",
            "enum": ["passthrough", "data_retrieval", "code_execution"],
        },
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["intent", "confidence", "rationale"],
    "additionalProperties": False,
}

_CHEAP_DEFAULTS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
}


def _select_classifier() -> tuple[Provider | None, str | None]:
    """Pick a cheap provider+model for classification from available credentials.

    Prefers Anthropic (Haiku), then OpenAI (mini). Returns ``(None, None)`` when
    no live upstream is configured, so the classifier stays on the heuristic.
    """
    override = settings.classifier_model
    if settings.anthropic_api_key:
        provider = AnthropicProvider()
        if provider.available():
            return provider, override or _CHEAP_DEFAULTS["anthropic"]
    if settings.openai_api_key:
        provider = OpenAIProvider()
        if provider.available():
            return provider, override or _CHEAP_DEFAULTS["openai"]
    return None, None


class IntentClassifier:
    """Classifies an incoming request into an :class:`IntentClassification`."""

    def __init__(self) -> None:
        self._provider: Provider | None = None
        self._model: str | None = None
        if settings.classifier_enabled:
            self._provider, self._model = _select_classifier()

    @property
    def uses_llm(self) -> bool:
        """True when a live cheap-model classifier is wired (else heuristic)."""
        return self._provider is not None

    async def classify(self, request: ChatCompletionRequest) -> IntentClassification:
        """Return the routing verdict, preferring the LLM pass when enabled."""
        if self._provider is not None and self._model is not None:
            verdict = await self._llm_classify(request)
            if verdict is not None:
                return verdict
        return heuristic_classify(request)

    async def _llm_classify(
        self, request: ChatCompletionRequest
    ) -> IntentClassification | None:
        """Cheap structured-output pass; ``None`` on any failure (fail open)."""
        assert self._provider is not None and self._model is not None
        try:
            raw = await self._provider.complete_json(
                system=_SYSTEM_PROMPT,
                user=request.last_user_message(),
                model=self._model,
                schema=_SCHEMA,
            )
            if not raw:
                return None
            return IntentClassification.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError, KeyError):
            return None  # model returned unusable JSON — fall back to heuristic
        except Exception:
            return None  # upstream/transport error — never break the request


classifier = IntentClassifier()
