"""Smoke tests for the Sentinel gateway (mock provider path, no API key)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_streams_sse() -> None:
    resp = client.post(
        "/v1/gateway/chat",
        json={
            "messages": [{"role": "user", "content": "hello there"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "data:" in body
    assert "[DONE]" in body


def test_chat_non_streaming_aggregates() -> None:
    resp = client.post(
        "/v1/gateway/chat",
        json={
            "messages": [{"role": "user", "content": "hello there"}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    assert data["choices"][0]["message"]["content"]


def test_supervisor_routes_code_intent() -> None:
    resp = client.post(
        "/v1/gateway/chat",
        json={
            "messages": [{"role": "user", "content": "please execute this script"}],
            "stream": False,
        },
    )
    assert resp.status_code == 200
    assert "code_execution" in resp.json()["choices"][0]["message"]["content"]
