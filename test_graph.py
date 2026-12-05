"""Graph routing and termination with a scripted LLM and a fixed retriever; no Ollama needed."""

import json
from typing import Any, Callable

from ragqa.config import load_config
from ragqa.graph import ANSWER_SCHEMA, GRADE_SCHEMA, REWRITE_SCHEMA, VERIFY_SCHEMA, build_graph, initial_state
from ragqa.retrieval import Hit

cfg = load_config()
MAX_RETRIEVAL = cfg["workflow"]["max_retrieval_retries"]
MAX_GENERATION = cfg["workflow"]["max_generation_retries"]

PASSAGE = "pathlib — Path.unlink\nIf missing_ok is false (the default), FileNotFoundError is raised if the path does not exist."
EVIDENCE = "If missing_ok is false (the default), FileNotFoundError is raised if the path does not exist."
HITS = [
    Hit("pathlib:pathlib.Path.unlink", PASSAGE, {"doc": "pathlib", "url": "u#unlink"}, 1.0),
    Hit("pathlib:pathlib.Path.rmdir", "pathlib — Path.rmdir\nRemove this directory.", {"doc": "pathlib", "url": "u#rmdir"}, 0.5),
]

Reply = Callable[[], dict[str, Any]]


class FakeRetriever:
    def __init__(self) -> None:
        self.searches: list[list[str]] = []

    def search(self, queries: list[str], top_k: int) -> list[Hit]:
        self.searches.append(list(queries))
        return HITS[:top_k]


class FakeLLM:
    def __init__(self, grade: Reply, answer: Reply, verify: Reply) -> None:
        self.replies = {id(GRADE_SCHEMA): grade, id(ANSWER_SCHEMA): answer,
                        id(VERIFY_SCHEMA): verify, id(REWRITE_SCHEMA): lambda: {"query": "Path.unlink missing_ok"}}
        self.calls = 0

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return self.replies[id(schema)]()


def invalid_json() -> dict[str, Any]:
    raise json.JSONDecodeError("bad", "", 0)


GOOD_GRADE = lambda: {"relevant": [1], "evidence": EVIDENCE}  # noqa: E731
NO_GRADE = lambda: {"relevant": [], "evidence": ""}  # noqa: E731
GOOD_ANSWER = lambda: {"answer": "FileNotFoundError.", "citations": [1]}  # noqa: E731
SUPPORTED = lambda: {"supported": True, "unsupported_claims": ""}  # noqa: E731
UNSUPPORTED = lambda: {"supported": False, "unsupported_claims": "made up"}  # noqa: E731


def run(llm: FakeLLM, retriever: FakeRetriever | None = None) -> dict[str, Any]:
    graph = build_graph(cfg, llm, retriever or FakeRetriever())
    return graph.invoke(initial_state(cfg, "What does Path.unlink raise for a missing file?"))


def test_supported_answer_is_accepted():
    state = run(FakeLLM(GOOD_GRADE, GOOD_ANSWER, SUPPORTED))
    assert state["termination"] == "answered"
    assert state["verified"] is True and state["retries"] == 0
    assert [hit.chunk_id for hit in state["cited"]] == ["pathlib:pathlib.Path.unlink"]


def test_insufficient_context_refuses_after_bounded_retries():
    retriever = FakeRetriever()
    state = run(FakeLLM(NO_GRADE, GOOD_ANSWER, SUPPORTED), retriever)
    assert state["termination"] == "refused_no_context"
    assert state["retries"] == MAX_RETRIEVAL and state["verified"] is None
    assert "answer" in state and "Path.unlink missing_ok" in state["answer"]
    assert retriever.searches[-1][0] == state["question"]


def test_unsupported_answer_refuses_after_bounded_regeneration():
    state = run(FakeLLM(GOOD_GRADE, GOOD_ANSWER, UNSUPPORTED))
    assert state["termination"] == "refused_unverified"
    assert state["verified"] is False and state["generation_attempts"] == MAX_GENERATION + 1


def test_invalid_json_everywhere_terminates():
    state = run(FakeLLM(invalid_json, invalid_json, invalid_json))
    assert state["termination"] == "refused_no_context"


def test_invalid_json_at_verify_refuses_unverified():
    state = run(FakeLLM(GOOD_GRADE, GOOD_ANSWER, invalid_json))
    assert state["termination"] == "refused_unverified"


def test_json_missing_keys_or_wrong_types_fails_closed():
    for bad in ({}, {"relevant": "1", "evidence": EVIDENCE}, {"relevant": [True], "evidence": None}):
        state = run(FakeLLM(lambda bad=bad: bad, GOOD_ANSWER, SUPPORTED))
        assert state["termination"] == "refused_no_context"
    state = run(FakeLLM(GOOD_GRADE, lambda: {"answer": "x"}, SUPPORTED))
    assert state["termination"] == "refused_unverified"
    state = run(FakeLLM(GOOD_GRADE, GOOD_ANSWER, lambda: {"supported": "yes"}))
    assert state["termination"] == "refused_unverified"


def test_citations_outside_retained_are_dropped():
    state = run(FakeLLM(GOOD_GRADE, lambda: {"answer": "x", "citations": [99, -1, 2]}, SUPPORTED))
    assert state["termination"] == "refused_unverified"


def test_evidence_words_out_of_order_are_not_evidence():
    shuffled = " ".join(reversed(EVIDENCE.split()))
    state = run(FakeLLM(lambda: {"relevant": [1], "evidence": shuffled}, GOOD_ANSWER, SUPPORTED))
    assert state["termination"] == "refused_no_context"


def test_retry_searches_with_original_question_and_rewrite():
    retriever = FakeRetriever()
    run(FakeLLM(NO_GRADE, GOOD_ANSWER, SUPPORTED), retriever)
    assert retriever.searches[0] == ["What does Path.unlink raise for a missing file?"]
    assert retriever.searches[1] == ["What does Path.unlink raise for a missing file?", "Path.unlink missing_ok"]
