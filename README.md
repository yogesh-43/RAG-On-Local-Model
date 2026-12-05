# RAG Q&A Assistant over Python Documentation

Offline question answering over three pinned Python 3.12.16 documentation pages.
Answers come from retrieved passages, with a citation, or the assistant refuses.

## Corpus

HTML pages saved from docs.python.org on 2026-12-04. Nothing is fetched at runtime.

| Doc | Version | Source URL | Local file |
|-----|---------|------------|------------|
| pathlib | Python 3.12.16 | https://docs.python.org/3.12/library/pathlib.html | corpus/pathlib.html |
| os.path | Python 3.12.16 | https://docs.python.org/3.12/library/os.path.html | corpus/os_path.html |
| datetime | Python 3.12.16 | https://docs.python.org/3.12/library/datetime.html | corpus/datetime.html |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

## Ingest

Needs Ollama running with `nomic-embed-text`. Rebuilds `data/chroma` from scratch.

```bash
python ingest.py
```

## Serve

```bash
uvicorn ragqa.api:app --host 127.0.0.1 --port 8000
```

## Evaluate

```bash
python evaluate.py
```

## Tests (no model needed)

```bash
pytest test_api.py test_graph.py -q
```

## Example `/query`

```bash
curl -s http://127.0.0.1:8000/query \
  -H 'content-type: application/json' \
  -d '{"question":"What does os.path.getsize raise if the file does not exist?"}'
```

Measured on this machine on 2026-12-04 (verified): HTTP 200 in 26.8 s.

```json
{
  "answer": "OSError",
  "refused": false,
  "citations": [{"doc": "os.path", "location": "https://docs.python.org/3.12/library/os.path.html#os.path.getsize", "chunk_id": "os.path:os.path.getsize"}],
  "termination": "answered"
}
```

A refusal is also HTTP 200, with `"refused": true`.

## Models tested and measured latency

| Role | Model | Where |
|------|--------|--------|
| LLM | `qwen2.5:3b` (Q4_K_M) via Ollama | `config.yaml` |
| Embeddings | `nomic-embed-text` via Ollama | `config.yaml` |
| Vector store | Chroma, local folder `data/chroma` | `config.yaml` |

Machine: 11th Gen Intel i7-1165G7, 4 cores, 16 GB RAM, CPU only.

`python evaluate.py` over the 20 questions, run 2026-12-05 on an idle machine (verified from that run): median 11.7 s, p95 30.4 s. The median is under the 20 s budget. The p95 is not. An earlier run of the same code while other processes were using the CPU gave median 22.8 s, so these numbers depend on the machine being otherwise idle. One live `/query` right after a cold start took 21.4 s (2026-12-05).

Startup answered `GET /documents` in well under 30 s (server ready in under 8 s; the documents call itself was 33 ms).

## AI assistants used

Grok, inside Cursor, drafted the question set, ingestion, retrieval, graph, evaluation, API and README. The quotes in `questions.jsonl` were checked against the saved HTML by a script (20/20 found). Claude Code (2026-12-05) added `test_graph.py` and the API timeout/503 tests, the ordered evidence check, schema checking of model replies, multi-query retry retrieval, the deadline-checked API run and the startup model warm-up, and re-ran the evaluation. I reviewed all of it and can explain every part.

The question set was written before the graph, but the repository was first committed after the system was built, so the git history does not prove that order.
