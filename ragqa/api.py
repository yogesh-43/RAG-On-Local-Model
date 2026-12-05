"""FastAPI app: POST /query and GET /documents.

The graph is compiled once at startup. A refusal is a 200 with refused true.
If the model server or the index cannot be used, /query returns 503.
A request that exceeds request_timeout_s returns 504 with the same fields,
instead of hanging. Only one /query runs at a time, so the timed-out run stops
at its next node boundary: at most one model call (llm.timeout_s) later.
At startup the models are loaded into memory in the background, so the first
/query does not pay the model load; /documents does not wait for it.
"""

import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from ragqa.config import load_config
from ragqa.graph import build_graph, initial_state, to_result
from ragqa.models import LLM, Embedder, make_embedder, make_llm
from ragqa.retrieval import Retriever

cfg = load_config()
graph = None
startup_error: str | None = None
executor = ThreadPoolExecutor(max_workers=1)
logger = logging.getLogger(__name__)
WARM_UP_SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


def warm_up(llm: LLM, embedder: Embedder) -> None:
    try:
        embedder.embed_query("warm up")
        llm.complete_json('Reply with {"ok": true}.', WARM_UP_SCHEMA)
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Model warm-up failed: %r", exc)


def run_graph(question: str, deadline: float) -> dict:
    state: dict = {}
    for state in graph.stream(initial_state(cfg, question), stream_mode="values"):
        if time.monotonic() > deadline:
            raise TimeoutError
    return state


@asynccontextmanager
async def lifespan(app: FastAPI):
    global graph, startup_error
    try:
        llm, embedder = make_llm(cfg), make_embedder(cfg)
        graph = build_graph(cfg, llm, Retriever(cfg, embedder))
        executor.submit(warm_up, llm, embedder)
    except Exception as exc:
        startup_error = type(exc).__name__
    yield
    executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(lifespan=lifespan)


class QueryIn(BaseModel):
    question: str = Field(max_length=cfg["api"]["max_question_chars"])

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question is empty")
        return value


def _unavailable() -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "Model or index is not available"})


@app.get("/documents")
def documents() -> list[dict]:
    path = cfg["paths"]["manifest_path"]
    if not path.exists():
        raise HTTPException(status_code=503, detail="Run python ingest.py before starting the API")
    return json.loads(path.read_text())


@app.post("/query")
def query(body: QueryIn):
    if graph is None:
        return _unavailable()
    request_id = str(uuid.uuid4())
    started = time.perf_counter()
    timeout_s = cfg["api"]["request_timeout_s"]
    future = executor.submit(run_graph, body.question, time.monotonic() + timeout_s)
    try:
        state = future.result(timeout=timeout_s)
    except FuturesTimeout:
        return JSONResponse(status_code=504, content={
            "request_id": request_id,
            "answer": "The request timed out before the workflow finished.",
            "refused": True,
            "citations": [],
            "retrieved": [],
            "retained": [],
            "verified": None,
            "retries": 0,
            "termination": "timeout",
            "latency_s": round(time.perf_counter() - started, 2),
        })
    except httpx.HTTPError:
        return _unavailable()
    except Exception:
        return JSONResponse(status_code=500, content={"detail": "Query failed"})
    return {
        "request_id": request_id,
        **to_result(state),
        "latency_s": round(time.perf_counter() - started, 2),
    }
