"""Sub-agent tests: keyword retrieval + the safe arithmetic sandbox (offline)."""

from __future__ import annotations

import asyncio

import pytest

from src.agents.retrieval import Document, KeywordRetriever
from src.agents.sandbox import UnsafeExpressionError, safe_eval
from src.agents.sub_agents import (
    CodeExecutionAgent,
    DataRetrievalAgent,
    _extract_expression,
)
from src.schemas import ChatCompletionRequest, ChatMessage


def _request(text: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[ChatMessage(role="user", content=text)])


# --- Retrieval ------------------------------------------------------------


def test_keyword_retriever_ranks_relevant_doc_first() -> None:
    retriever = KeywordRetriever()
    hits = asyncio.run(retriever.search("what is the semantic cache", k=3))
    assert hits, "expected at least one match"
    assert hits[0].document.id == "semantic-cache"
    # Scores are sorted descending.
    assert all(
        hits[i].score >= hits[i + 1].score for i in range(len(hits) - 1)
    )


def test_keyword_retriever_returns_empty_on_no_overlap() -> None:
    retriever = KeywordRetriever()
    assert asyncio.run(retriever.search("zzz")) == []


def test_data_retrieval_agent_grounds_and_cites() -> None:
    agent = DataRetrievalAgent()
    out = asyncio.run(agent.run(_request("how does the fallback provider work")))
    assert "### Data Retrieval" in out
    assert "source:" in out  # citation present
    assert "fallback" in out.lower()


def test_data_retrieval_agent_handles_no_match() -> None:
    empty = KeywordRetriever(corpus=(Document(id="x", source="s", text="apples"),))
    agent = DataRetrievalAgent(backend=empty)
    out = asyncio.run(agent.run(_request("quantum chromodynamics")))
    assert "No indexed context matched" in out


# --- Sandbox: correctness -------------------------------------------------


def test_safe_eval_arithmetic() -> None:
    assert safe_eval("2 + 3 * 4") == 14
    assert safe_eval("(2 + 3) * 4") == 20
    assert safe_eval("10 / 4") == 2.5
    assert safe_eval("2 ** 10") == 1024
    assert safe_eval("-5 + 2") == -3


def test_safe_eval_whitelisted_functions_and_constants() -> None:
    assert safe_eval("sqrt(16)") == 4
    assert safe_eval("max(1, 7, 3)") == 7
    assert round(safe_eval("cos(0)")) == 1
    assert safe_eval("floor(pi)") == 3


def test_extract_expression_strips_prose_and_caret() -> None:
    assert _extract_expression("please compute 2 + 2") == "2 + 2"
    assert _extract_expression("What is 3^3?") == "3**3"
    assert _extract_expression("run ```\n5 * 5\n```") == "5 * 5"


# --- Sandbox: safety (the important part) ---------------------------------


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",  # import / call escape
        "().__class__",  # attribute / dunder walk
        "open('secret')",  # non-whitelisted call
        "x + 1",  # unknown name
        "9 ** 9 ** 9",  # runaway exponent (blows up int size)
        "[i for i in range(10)]",  # comprehension
        "lambda: 1",  # lambda
        "1 if True else 2",  # conditional expression
    ],
)
def test_safe_eval_rejects_unsafe(expr: str) -> None:
    with pytest.raises(UnsafeExpressionError):
        safe_eval(expr)


def test_code_agent_evaluates(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = CodeExecutionAgent()
    out = asyncio.run(agent.run(_request("calculate 6 * 7")))
    assert "Result:" in out
    assert "42" in out


def test_code_agent_reports_boundary_for_arbitrary_code() -> None:
    agent = CodeExecutionAgent()
    out = asyncio.run(agent.run(_request("run import os; os.remove('/')")))
    assert "intentionally not supported" in out
