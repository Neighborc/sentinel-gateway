"""OpenAI-compatible request/response schemas shared across the gateway.

Kept in a dependency-free leaf module so ``routes``, ``llm_provider``, and the
agent layer can all import these without creating an import cycle.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class ChatMessage(BaseModel):
    role: Role
    content: str


class ChatCompletionRequest(BaseModel):
    """A standard streaming chat-completion body (OpenAI shape)."""

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = True
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    user: str | None = None

    def prompt_text(self) -> str:
        """Flatten messages into a single string for embedding / cache keys."""
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)

    def last_user_message(self) -> str:
        for message in reversed(self.messages):
            if message.role == "user":
                return message.content
        return self.messages[-1].content


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
