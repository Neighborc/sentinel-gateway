"""Provider registry and selection.

``build_provider`` maps a config name to a concrete provider; ``select_primary``
resolves the ``"auto"`` sentinel to the first provider that actually has
credentials, so the gateway always has a working primary (falling back to the
mock pool when nothing is configured).
"""

from __future__ import annotations

from src.config import settings
from src.services.providers.anthropic_provider import (
    AnthropicProvider,
    BedrockAnthropicProvider,
)
from src.services.providers.base import Provider, ProviderExhaustedError
from src.services.providers.mock_provider import MockProvider
from src.services.providers.openai_provider import OpenAIProvider

__all__ = [
    "Provider",
    "ProviderExhaustedError",
    "build_provider",
    "select_primary",
    "select_fallback",
]

# Order used to resolve "auto": first available wins.
_AUTO_ORDER = ("openai", "anthropic")


def build_provider(name: str) -> Provider:
    """Construct a provider by config name. Unknown names fall back to mock."""
    match name:
        case "openai":
            return OpenAIProvider()
        case "anthropic":
            return AnthropicProvider()
        case "bedrock":
            return BedrockAnthropicProvider()
        case _:
            return MockProvider()


def select_primary() -> Provider:
    """Resolve the configured primary provider, honoring the ``auto`` sentinel."""
    if settings.primary_provider != "auto":
        provider = build_provider(settings.primary_provider)
        if provider.available():
            return provider
        # Configured provider has no credentials — degrade rather than crash.
        return MockProvider()

    for name in _AUTO_ORDER:
        provider = build_provider(name)
        if provider.available():
            return provider
    return MockProvider()


def select_fallback() -> Provider:
    """Resolve the fallback provider; degrades to mock when unavailable."""
    provider = build_provider(settings.fallback_provider)
    return provider if provider.available() else MockProvider()
