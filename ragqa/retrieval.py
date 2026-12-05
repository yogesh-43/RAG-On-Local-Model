"""Chroma + BM25 search.

Dense search finds passages that mean the same as the question; BM25 finds
exact tokens such as "%j" or "hardlink_to" that embeddings blur together.
search() merges both rankings of every query with reciprocal rank fusion (RRF).
"""

import re
from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from ragqa.models import Embedder

TOKEN = re.compile(r"%?\w+")


def chroma_client(cfg: dict[str, Any]) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(cfg["paths"]["chroma_path"]),
        settings=Settings(anonymized_telemetry=False),
    )


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@dataclass
class Hit:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    score: float


class Retriever:
    def __init__(self, cfg: dict[str, Any], embedder: Embedder) -> None:
        self.embedder = embedder
        self.candidates = cfg["retrieval"]["candidates_per_method"]
        self.rrf_k = cfg["retrieval"]["rrf_k"]
        self.collection = chroma_client(cfg).get_collection(cfg["vector_store"]["collection"])

        stored = self.collection.get(include=["documents", "metadatas"])
        self.ids: list[str] = stored["ids"]
        self.texts = dict(zip(stored["ids"], stored["documents"]))
        self.metadatas = dict(zip(stored["ids"], stored["metadatas"]))
        self.bm25 = BM25Okapi([tokenize(text) for text in stored["documents"]])

    def dense(self, query: str, k: int) -> list[str]:
        result = self.collection.query(query_embeddings=[self.embedder.embed_query(query)], n_results=k)
        return result["ids"][0]

    def keyword(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.ids)), key=lambda i: scores[i], reverse=True)
        return [self.ids[i] for i in ranked[:k] if scores[i] > 0]

    def search(self, queries: list[str], top_k: int) -> list[Hit]:
        fused: dict[str, float] = {}
        for query in queries:
            for ranking in (self.dense(query, self.candidates), self.keyword(query, self.candidates)):
                for rank, chunk_id in enumerate(ranking, start=1):
                    fused[chunk_id] = fused.get(chunk_id, 0.0) + 1 / (self.rrf_k + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [Hit(i, self.texts[i], self.metadatas[i], fused[i]) for i in best]
