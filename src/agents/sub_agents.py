"""Specialized functional modules dispatched by the Supervisor (Component #3).

Each sub-agent takes the request context and returns a Markdown fragment. The
contract (async ``run`` returning Markdown) is what the Supervisor depends on, so
backends can deepen — a real vector store behind retrieval, a richer sandbox
behind execution — without touching the routing or synthesis code.

  * :class:`DataRetrievalAgent` grounds an answer in retrieved snippets via the
    pluggable :mod:`src.agents.retrieval` backend, with sources cited.
  * :class:`CodeExecutionAgent` evaluates a mathematical expression through the
    safe AST sandbox in :mod:`src.agents.sandbox` — never :func:`eval`.
"""

from __future__ import annotations

import re

from src.agents.retrieval import Retriever, retriever
from src.agents.sandbox import UnsafeExpressionError, safe_eval
from src.schemas import ChatCompletionRequest


class SubAgent:
    """Common contract for a routable specialized agent."""

    name: str = "base"

    async def run(self, request: ChatCompletionRequest) -> str:
        raise NotImplementedError


class DataRetrievalAgent(SubAgent):
    """Grounds answers in retrieved context (pluggable RAG/DB/search backend)."""

    name = "data_retrieval"

    def __init__(self, backend: Retriever = retriever, *, top_k: int = 3) -> None:
        self._retriever = backend
        self._top_k = top_k

    async def run(self, request: ChatCompletionRequest) -> str:
        query = request.last_user_message()
        hits = await self._retriever.search(query, k=self._top_k)

        if not hits:
            return (
                "### Data Retrieval\n"
                f"No indexed context matched **{query!r}**. "
                "The answer would fall back to the base model's own knowledge."
            )

        lines = [
            "### Data Retrieval",
            f"Grounded **{query!r}** in {len(hits)} source"
            f"{'s' if len(hits) > 1 else ''}:\n",
        ]
        for rank, hit in enumerate(hits, start=1):
            doc = hit.document
            lines.append(
                f"{rank}. {doc.text}\n"
                f"   — _source: `{doc.source}` (relevance {hit.score:.2f})_"
            )
        return "\n".join(lines)


# Common lead-ins we strip before trying to read a bare expression.
_COMMAND_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+)?"
    r"(?:compute|calculate|evaluate|eval|run|execute|solve|what\s+is|what's)\b[:\s]*",
    re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9]*)?\n?(?P<body>.*?)```", re.DOTALL)


def _extract_expression(message: str) -> str:
    """Pull a candidate arithmetic expression out of a natural-language ask."""
    fenced = _CODE_FENCE_RE.search(message)
    candidate = fenced.group("body") if fenced else message
    candidate = _COMMAND_PREFIX_RE.sub("", candidate).strip()
    candidate = candidate.rstrip("?.! ")
    # `^` reads as exponentiation to most humans; Python spells that `**`.
    return candidate.replace("^", "**")


class CodeExecutionAgent(SubAgent):
    """Evaluates a mathematical expression in a safe, no-``eval`` sandbox."""

    name = "code_execution"

    async def run(self, request: ChatCompletionRequest) -> str:
        message = request.last_user_message()
        expression = _extract_expression(message)

        if not expression:
            return self._boundary(message)

        try:
            result = safe_eval(expression)
        except UnsafeExpressionError as exc:
            return self._boundary(message, reason=str(exc))

        return (
            "### Code Execution\n"
            f"Evaluated `{expression}` in the arithmetic sandbox:\n\n"
            f"**Result:** `{result}`"
        )

    @staticmethod
    def _boundary(message: str, *, reason: str | None = None) -> str:
        detail = f" ({reason})" if reason else ""
        return (
            "### Code Execution\n"
            f"Requested task: `{message}`\n\n"
            f"The sandbox only evaluates self-contained arithmetic expressions "
            f"and couldn't run this{detail}. Arbitrary code execution is "
            "intentionally not supported."
        )


# Registry keyed by the intent label the Supervisor produces.
SUB_AGENTS: dict[str, SubAgent] = {
    DataRetrievalAgent.name: DataRetrievalAgent(),
    CodeExecutionAgent.name: CodeExecutionAgent(),
}
