"""LangGraph workflow: retrieve, grade, rewrite, generate, verify.

Every path ends in accept or refuse. Both loops are bounded by counters in
state: rewrite -> retrieve by max_retrieval_retries, verify -> generate by
max_generation_retries. An answer is only generated from context the grader
judged sufficient, and only returned if verification passed.

Sufficiency is decided in code, not by the model's yes/no: the grader must copy
the sentence that answers the question, and the context is sufficient only if
that sentence's words appear, in order, in one of the retrieved passages.

A retry searches with the original question and every rewrite together, so a
rewrite adds passages instead of replacing the ones the question found.

The grade, generate and verify prompts all start with the same block of
retrieved passages, so the model server reuses its cached prompt instead of
reading the passages three times. On CPU this is most of the latency budget.

If the model returns invalid JSON, or JSON without the schema's required keys
and types, the step fails closed: the grader treats the context as insufficient
and the verifier treats the answer as unsupported.
Errors reaching the model server propagate to the caller.

Render the graph: python -m ragqa.graph > graph.mmd
"""

import json
import re
from difflib import SequenceMatcher
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from ragqa.models import LLM
from ragqa.retrieval import Hit, Retriever


class State(TypedDict, total=False):
    question: str
    queries: list[str]
    top_k: int
    hits: list[Hit]
    retained: list[Hit]
    sufficient: bool
    retries: int
    answer: str
    cited: list[Hit]
    generation_attempts: int
    verified: bool | None
    verification_issue: str
    termination: str


GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "relevant": {"type": "array", "items": {"type": "integer"}},
        "evidence": {"type": "string"},
    },
    "required": ["relevant", "evidence"],
}
REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "citations"],
}
VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "supported": {"type": "boolean"},
        "unsupported_claims": {"type": "string"},
    },
    "required": ["supported", "unsupported_claims"],
}

CONTEXT = """Documentation passages:

{passages}

Developer question: {question}

"""

GRADE_TASK = """Task: find the sentence in the passages above that answers the question. Use only the passages, not your own knowledge.
Return JSON:
- "relevant": numbers of the passages that contain information needed for the answer
- "evidence": the sentence that answers the question, copied exactly from a passage, or "" if no passage answers it
"""

ANSWER_TASK = """Task: answer the question using only passages {numbers}.
Be short and factual. Do not add any fact that those passages do not state.
{feedback}Return JSON:
- "answer": the answer
- "citations": numbers of the passages the answer relies on
"""

VERIFY_TASK = """Task: check this answer against passages {numbers}.
Answer: {answer}
Return JSON:
- "supported": true only if every factual claim in the answer is written in those passages. A claim that is true but not written there is unsupported.
- "unsupported_claims": the unsupported claims, or ""
"""

REWRITE_PROMPT = """A search over Python documentation ({docs}) did not find a passage that answers this question.

Question: {question}
Previous search: {query}

Write a different short search query, using the function, method or option names the documentation would likely use.
Return JSON: {{"query": "..."}}
"""


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def conforms(value: Any, schema: dict[str, Any]) -> bool:
    kind = schema["type"]
    if kind == "object":
        return isinstance(value, dict) and all(
            key in value and conforms(value[key], schema["properties"][key]) for key in schema["required"])
    if kind == "array":
        return isinstance(value, list) and all(conforms(item, schema["items"]) for item in value)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, {"string": str, "boolean": bool}[kind])


def numbered(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{n}] {hit.text}" for n, hit in enumerate(hits, start=1))


def numbers_of(hits: list[Hit], chosen: list[Hit]) -> str:
    return ", ".join(str(hits.index(hit) + 1) for hit in chosen)


def pick(hits: list[Hit], numbers: list[int], allowed: list[Hit]) -> list[Hit]:
    return [hits[n - 1] for n in dict.fromkeys(numbers) if 1 <= n <= len(hits) and hits[n - 1] in allowed]


def build_graph(cfg: dict[str, Any], llm: LLM, retriever: Retriever):
    max_retrieval_retries = cfg["workflow"]["max_retrieval_retries"]
    max_generation_retries = cfg["workflow"]["max_generation_retries"]
    top_k_on_retry = cfg["retrieval"]["top_k_on_retry"]
    evidence_min_words = cfg["workflow"]["evidence_min_words"]
    evidence_min_overlap = cfg["workflow"]["evidence_min_overlap"]
    doc_names = ", ".join(doc["name"] for doc in cfg["docs"])

    def evidence_source(evidence: str, hits: list[Hit]) -> Hit | None:
        evidence_words = words(evidence)
        if len(evidence_words) < evidence_min_words:
            return None
        for hit in hits:
            matcher = SequenceMatcher(None, evidence_words, words(hit.text), autojunk=False)
            matched = sum(block.size for block in matcher.get_matching_blocks())
            if matched / len(evidence_words) >= evidence_min_overlap:
                return hit
        return None

    def ask(prompt: str, schema: dict[str, Any]) -> dict[str, Any] | None:
        try:
            reply = llm.complete_json(prompt, schema)
        except json.JSONDecodeError:
            return None
        return reply if conforms(reply, schema) else None

    def context(state: State) -> str:
        return CONTEXT.format(passages=numbered(state["hits"]), question=state["question"])

    def retrieve(state: State) -> State:
        return {"hits": retriever.search(state["queries"], state["top_k"])}

    def grade(state: State) -> State:
        result = ask(context(state) + GRADE_TASK, GRADE_SCHEMA)
        if result is None:
            return {"retained": [], "sufficient": False}
        retained = pick(state["hits"], result["relevant"], state["hits"])
        source = evidence_source(result["evidence"], state["hits"])
        if source is not None and source not in retained:
            retained.append(source)
        return {"retained": retained, "sufficient": source is not None}

    def rewrite(state: State) -> State:
        prompt = REWRITE_PROMPT.format(docs=doc_names, question=state["question"], query=state["queries"][-1])
        result = ask(prompt, REWRITE_SCHEMA)
        query = result["query"].strip() if result else ""
        return {
            "queries": state["queries"] + [query or state["question"]],
            "top_k": top_k_on_retry,
            "retries": state["retries"] + 1,
        }

    def generate(state: State) -> State:
        feedback = ""
        if state.get("verification_issue"):
            feedback = f"A previous answer made unsupported claims ({state['verification_issue']}); leave them out.\n"
        task = ANSWER_TASK.format(numbers=numbers_of(state["hits"], state["retained"]), feedback=feedback)
        attempts = state["generation_attempts"] + 1
        result = ask(context(state) + task, ANSWER_SCHEMA)
        if result is None:
            return {"answer": "", "cited": [], "generation_attempts": attempts}
        return {
            "answer": result["answer"].strip(),
            "cited": pick(state["hits"], result["citations"], state["retained"]),
            "generation_attempts": attempts,
        }

    def verify(state: State) -> State:
        if not state["answer"] or not state["cited"]:
            return {"verified": False, "verification_issue": "the answer is empty or cites no retained passage"}
        task = VERIFY_TASK.format(numbers=numbers_of(state["hits"], state["cited"]), answer=state["answer"])
        result = ask(context(state) + task, VERIFY_SCHEMA)
        if result is None:
            return {"verified": False, "verification_issue": "verifier returned invalid JSON"}
        return {"verified": bool(result["supported"]), "verification_issue": result["unsupported_claims"]}

    def accept(state: State) -> State:
        return {"termination": "answered"}

    def refuse(state: State) -> State:
        if state.get("verified") is False:
            return {
                "answer": "I found related passages but could not produce an answer they fully support "
                          f"({state['verification_issue']}).",
                "termination": "refused_unverified",
            }
        searches = " and ".join(f'"{q}"' for q in state["queries"])
        return {
            "answer": f"The documentation I hold ({doc_names}) does not cover this. "
                      f"I searched for {searches} and found no passage that answers it.",
            "termination": "refused_no_context",
        }

    def after_grade(state: State) -> str:
        if state["sufficient"]:
            return "generate"
        if state["retries"] < max_retrieval_retries:
            return "rewrite"
        return "refuse"

    def after_verify(state: State) -> str:
        if state["verified"]:
            return "accept"
        if state["generation_attempts"] <= max_generation_retries:
            return "generate"
        return "refuse"

    graph = StateGraph(State)
    for name, node in [("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite), ("generate", generate),
                       ("verify", verify), ("accept", accept), ("refuse", refuse)]:
        graph.add_node(name, node)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "refuse"])
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", after_verify, ["accept", "generate", "refuse"])
    graph.add_edge("accept", END)
    graph.add_edge("refuse", END)
    return graph.compile()


def initial_state(cfg: dict[str, Any], question: str) -> State:
    return {
        "question": question,
        "queries": [question],
        "top_k": cfg["retrieval"]["top_k"],
        "retries": 0,
        "generation_attempts": 0,
        "verified": None,
    }


def to_result(state: State) -> dict[str, Any]:
    """The results.jsonl / POST /query fields, without id, request_id and latency_s."""
    answered = state["termination"] == "answered"
    return {
        "answer": state["answer"],
        "refused": not answered,
        "citations": [
            {"doc": hit.metadata["doc"], "location": hit.metadata["url"], "chunk_id": hit.chunk_id}
            for hit in state.get("cited", [])
        ] if answered else [],
        "retrieved": [hit.chunk_id for hit in state["hits"]],
        "retained": [hit.chunk_id for hit in state.get("retained", [])],
        "verified": state["verified"],
        "retries": state["retries"],
        "termination": state["termination"],
    }


if __name__ == "__main__":
    from ragqa.config import load_config
    from ragqa.models import make_embedder, make_llm

    config = load_config()
    app = build_graph(config, make_llm(config), Retriever(config, make_embedder(config)))
    print(app.get_graph().draw_mermaid())
