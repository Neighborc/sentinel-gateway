"""Centralized configuration for the Sentinel Gateway.

Values are read from the environment (or a local ``.env`` file) exactly once at
import time via :data:`settings`. Keep every tunable in this module so that the
gateway, services, and agents share a single source of truth.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from the environment.

    Anything with a sane default can boot with zero configuration so the app
    runs out of the box; secrets (API keys) are optional and, when absent, the
    provider layer transparently falls back to a local mock stream.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Service identity -------------------------------------------------
    app_name: str = "sentinel-gateway"
    environment: str = "local"
    log_level: str = "INFO"

    # --- AWS / CloudWatch -------------------------------------------------
    aws_region: str = "us-east-1"
    cloudwatch_log_group: str | None = None  # None => structured JSON to stdout

    # --- Provider selection ----------------------------------------------
    # "auto" picks the first provider with credentials (openai -> anthropic ->
    # mock). Pin one explicitly: "openai" | "anthropic" | "bedrock" | "mock".
    # Primary and fallback may be different providers (e.g. openai + bedrock).
    primary_provider: str = "auto"
    fallback_provider: str = "mock"

    # --- OpenAI-compatible provider --------------------------------------
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"

    # --- Anthropic (Claude) provider -------------------------------------
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-4-8"
    # Off by default: a passthrough proxy favors low latency. Enable to send
    # Claude adaptive thinking on requests that benefit from deeper reasoning.
    anthropic_adaptive_thinking: bool = False

    # --- Amazon Bedrock (Claude) provider --------------------------------
    bedrock_region: str = "us-east-1"
    bedrock_model: str = "anthropic.claude-opus-4-8"

    # --- Intent classifier (agents/classifier.py) ------------------------
    # Off by default: the Supervisor uses a zero-latency keyword heuristic. Turn
    # on to route with a cheap structured-output model pass (validated into the
    # same IntentClassification type); it fails open to the heuristic on any
    # error. classifier_model overrides the per-provider cheap default.
    classifier_enabled: bool = False
    classifier_model: str | None = None

    # --- Resiliency knobs (services/llm_provider.py) ----------------------
    max_retries: int = 3
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 8.0

    # --- Semantic cache (services/cache.py) -------------------------------
    # Set qdrant_url to ":memory:" to run an embedded (in-process) vector store
    # with no external Qdrant server — handy for local dev, demos, and tests.
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "sentinel_semantic_cache"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    cache_similarity_threshold: float = 0.95
    cache_enabled: bool = False  # opt-in: enabling loads fastembed + Qdrant

    @property
    def qdrant_in_memory(self) -> bool:
        """True when the vector store should run embedded in-process."""
        return self.qdrant_url.strip().lower() in {"", ":memory:", "memory"}

    @property
    def has_primary_provider(self) -> bool:
        """True when a live upstream (not the mock pool) is configured."""
        return bool(self.openai_api_key or self.anthropic_api_key)

    @property
    def primary_model(self) -> str:
        """Display/label default for the active primary provider.

        The live provider resolves its own model per request; this is the label
        used for cache replays and non-streaming aggregation.
        """
        explicit = {
            "openai": self.openai_model,
            "anthropic": self.anthropic_model,
            "bedrock": self.bedrock_model,
            "mock": "sentinel-mock",
        }
        if self.primary_provider in explicit:
            return explicit[self.primary_provider]
        # auto
        if self.openai_api_key:
            return self.openai_model
        if self.anthropic_api_key:
            return self.anthropic_model
        return self.openai_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()


settings: Settings = get_settings()
