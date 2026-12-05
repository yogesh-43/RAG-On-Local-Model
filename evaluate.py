"""Run questions.jsonl through the graph, write results.jsonl and print the metrics.

A gold passage matches a chunk when the doc and section anchor are the same and
the chunk contains the quote (whitespace collapsed). hit@k counts a question
when at least one of its gold passages is among its retrieved (or retained)
chunks; retrieved is the last retrieval attempt, so it reflects any retry.

Run after ingest.py: python evaluate.py
"""

import json
import re
import statistics
import time
from collections import Counter, defaultdict

import httpx

from ragqa.config import load_config
from ragqa.graph import build_graph, initial_state, to_result
from ragqa.models import make_embedder, make_llm
from ragqa.retrieval import Retriever


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def gold_chunk_ids(retriever: Retriever, passage: dict[str, str]) -> set[str]:
    return {
        chunk_id for chunk_id in retriever.ids
        if retriever.metadatas[chunk_id]["doc"] == passage["doc"]
        and retriever.metadatas[chunk_id]["section"] == passage["section"]
        and normalize(passage["quote"]) in normalize(retriever.texts[chunk_id])
    }


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    retriever = Retriever(cfg, make_embedder(cfg))
    app = build_graph(cfg, make_llm(cfg), retriever)
    questions = [json.loads(line) for line in open(paths["questions_path"])]

    results = []
    with open(paths["results_path"], "w") as out:
        for q in questions:
            start = time.perf_counter()
            try:
                result = to_result(app.invoke(initial_state(cfg, q["question"])))
            except httpx.HTTPError as exc:
                result = {"answer": "", "refused": False, "citations": [], "retrieved": [], "retained": [],
                          "verified": None, "retries": 0, "termination": f"error: {type(exc).__name__}"}
            row = {"id": q["id"], **result, "latency_s": round(time.perf_counter() - start, 2)}
            out.write(json.dumps(row) + "\n")
            out.flush()
            results.append(row)
            print(f"{q['id']} {q['category']:17} {row['termination']:18} retries={row['retries']} "
                  f"{row['latency_s']:5.1f}s  {row['answer'][:70]}")

    k = cfg["retrieval"]["top_k"]
    hits: dict[str, Counter] = defaultdict(Counter)
    for q, row in zip(questions, results):
        if q["category"] == "unanswerable":
            continue
        golds = [gold_chunk_ids(retriever, p) for p in q["gold_passages"]]
        hits[q["category"]]["total"] += 1
        hits[q["category"]]["retrieved"] += any(g & set(row["retrieved"]) for g in golds)
        hits[q["category"]]["retained"] += any(g & set(row["retained"]) for g in golds)

    print(f"\nRetrieval (hit@{k}, at least one gold passage):")
    for category, c in hits.items():
        print(f"  {category:17} retrieved {c['retrieved']}/{c['total']}  retained {c['retained']}/{c['total']}")

    unanswerable = [r for q, r in zip(questions, results) if q["category"] == "unanswerable"]
    answerable = [r for q, r in zip(questions, results) if q["category"] != "unanswerable"]
    print("\nRefusals:")
    print(f"  unanswerable refused: {sum(r['refused'] for r in unanswerable)}/{len(unanswerable)}")
    print(f"  answerable wrongly refused: {sum(r['refused'] for r in answerable)}/{len(answerable)}")

    latencies = sorted(r["latency_s"] for r in results)
    p95 = latencies[min(len(latencies) - 1, round(0.95 * (len(latencies) - 1)))]
    print(f"\nLatency: median {statistics.median(latencies):.1f}s, p95 {p95:.1f}s")
    print("Terminations:", dict(Counter(r["termination"] for r in results)))


if __name__ == "__main__":
    main()
