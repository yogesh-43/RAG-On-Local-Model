"""LLM and embedding clients.

Callers depend on the LLM and Embedder protocols, so changing a model or
provider is a config change, not a code change.
"""

import json
from typing import Any, Protocol

import httpx


class LLM(Protocol):
    def complete_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return the model's reply parsed as JSON matching schema.

        Raises json.JSONDecodeError if the reply is not valid JSON, and
        httpx.HTTPError if the model server cannot be reached.
        """
        ...


class OllamaLLM:
    def __init__(self, model: str, base_url: str, temperature: float, max_tokens: int,
                 context_tokens: int, keep_alive: str, timeout_s: float) -> None:
        self.model = model
        self.keep_alive = keep_alive
        self.options = {"temperature": temperature, "num_predict": max_tokens, "num_ctx": context_tokens}
        self.client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        response = self.client.post("/api/chat", json={
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema,
            "options": self.options,
            "keep_alive": self.keep_alive,
            "stream": False,
        })
        response.raise_for_status()
        return json.loads(response.json()["message"]["content"])


def make_llm(cfg: dict[str, Any]) -> LLM:
    settings = dict(cfg["llm"])
    provider = settings.pop("provider")
    if provider == "ollama":
        return OllamaLLM(**settings)
    raise ValueError(f"Unknown LLM provider: {provider}")


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    def __init__(self, model: str, base_url: str, query_prefix: str,
                 document_prefix: str, batch_size: int, timeout_s: float) -> None:
        self.model = model
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size
        self.client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.post("/api/embed", json={"model": self.model, "input": texts})
        response.raise_for_status()
        return response.json()["embeddings"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            vectors.extend(self._embed([self.document_prefix + t for t in batch]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]


def make_embedder(cfg: dict[str, Any]) -> Embedder:
    settings = dict(cfg["embeddings"])
    provider = settings.pop("provider")
    if provider == "ollama":
        return OllamaEmbedder(**settings)
    raise ValueError(f"Unknown embeddings provider: {provider}")
