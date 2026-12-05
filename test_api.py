"""Checks that do not call the language model: validation, /documents, timeout and 503."""

import time

import httpx
from fastapi.testclient import TestClient

from ragqa import api
from ragqa.api import app

client = TestClient(app)


def test_documents_lists_the_three_docs():
    response = client.get("/documents")
    assert response.status_code == 200
    names = {doc["name"] for doc in response.json()}
    assert names == {"pathlib", "os.path", "datetime"}
    assert all(doc["chunks"] > 0 and doc["ingested_at"] for doc in response.json())


def test_empty_and_blank_questions_are_rejected():
    for body in ({"question": ""}, {"question": "   "}):
        response = client.post("/query", json=body)
        assert response.status_code == 422


def test_oversized_question_is_rejected():
    response = client.post("/query", json={"question": "x" * 1001})
    assert response.status_code == 422


def test_non_json_body_is_rejected():
    response = client.post("/query", content="what is pathlib?", headers={"content-type": "text/plain"})
    assert response.status_code == 422


class SlowGraph:
    def __init__(self) -> None:
        self.steps = 0

    def stream(self, state, stream_mode):
        for _ in range(3):
            self.steps += 1
            yield state
            time.sleep(0.4)


class DownGraph:
    def stream(self, state, stream_mode):
        raise httpx.ConnectError("refused")
        yield state


def test_timeout_returns_504_and_stops_the_run(monkeypatch):
    slow = SlowGraph()
    monkeypatch.setattr(api, "graph", slow)
    monkeypatch.setitem(api.cfg["api"], "request_timeout_s", 0.2)
    response = client.post("/query", json={"question": "what is pathlib?"})
    assert response.status_code == 504
    assert response.json()["termination"] == "timeout"
    time.sleep(1.2)
    assert slow.steps == 2


def test_model_server_down_returns_503(monkeypatch):
    monkeypatch.setattr(api, "graph", DownGraph())
    response = client.post("/query", json={"question": "what is pathlib?"})
    assert response.status_code == 503
