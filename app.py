"""Web demo for the RAG pipeline: ask a question, get an answer with its sources.

    python app.py        # http://localhost:8502

The page opens on saved results, so it works without a model. Live questions need an LLM
(``ANTHROPIC_API_KEY`` in ``.env``, or Ollama) and build the search index the first time.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from collections import OrderedDict
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src import llm
from src.index import EMB_TAG
from src.pipeline import ContextCondition, RAGPipeline, load_corpus

HERE = os.path.dirname(os.path.abspath(__file__))
EMB_DIR = os.path.join(HERE, "data/processed/emb_cache")
META_DIR = os.path.join(HERE, "data/processed/meta")
INDEX_PATH = os.path.join(EMB_DIR, f"{EMB_TAG}__fiqa_docs.npy")
DEMO_PATH = os.path.join(HERE, "results/phase7_demo.json")
EXAMPLES = ["957", "1871", "5592"]
MAX_JOBS = 50

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="RAG Pipeline Optimizer")
jobs: "OrderedDict[str, dict]" = OrderedDict()
run_lock = threading.Lock()
pipeline: Optional[RAGPipeline] = None
building: dict = {}
building_lock = threading.Lock()   # held only for the dict ops below, never across the build


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


def sources(context) -> list:
    return [{"label": label, "text": text, "cut": text != pipeline.corpus.doc_text(doc_id, None)}
            for label, doc_id, text in context]


def get_pipeline(job: dict) -> RAGPipeline:
    """Load the posts, index and search model once. Call it with ``run_lock`` held."""
    global pipeline
    if pipeline is None:
        job["stage"] = "loading"

        def show(done: int, total: int):
            with building_lock:
                building.update(stage="indexing", done=done, total=total)
                job.update(building)

        try:
            loaded = RAGPipeline(load_corpus("fiqa", EMB_DIR, META_DIR, progress=show,
                                             domain="personal finance and investing"))
        finally:
            with building_lock:
                building.clear()
        loaded.corpus.retriever.encode_query(["warm up"])
        pipeline = loaded
    return pipeline


def preload() -> None:
    """Load in the background at startup, so the first question does not have to wait for it."""
    try:
        with run_lock:
            get_pipeline({})
    except Exception:
        log.exception("early loading failed, so the first question will try again")


def run_job(job: dict, question: str) -> None:
    def on_stage(stage: str, context=()):
        job.update(stage=stage, sources=sources(context))

    try:
        with run_lock:
            if pipeline is None and not os.path.exists(INDEX_PATH):
                llm.check()
            result = get_pipeline(job).answer(question, ContextCondition.HYDE_N, on_stage=on_stage)
        job.update(stage="done", answer=result.answer, seconds=result.latency_s)
    except llm.LLMError as e:
        job.update(stage="error", error=str(e))
    except Exception:
        log.exception("live question failed")
        job.update(stage="error", error="Something went wrong. The terminal running the app has the details.")


@app.get("/")
def home():
    return FileResponse(os.path.join(HERE, "web/index.html"))


@app.get("/api/start")
def start():
    """Saved examples, average scores and whether live questions can run."""
    demo = json.load(open(DEMO_PATH))["data"]
    examples = [{"question": demo[q]["question"],
                 "answer": demo[q]["conditions"]["hydeN"]["answer"],
                 "sources": [{"label": p["label"], "text": p["snippet"]}
                             for p in demo[q]["conditions"]["hydeN"]["context"]]}
                for q in EXAMPLES]
    scores = {c: sum(r["conditions"][c]["correctness"] for r in demo.values()) / len(demo)
              for c in ("adversarial", "closed_book", "strong", "hydeN")}
    model, problem = None, None
    try:
        model = llm.resolve_model(llm.resolve_provider())
    except llm.LLMError as e:
        problem = str(e)
    return {"examples": examples, "scores": scores, "model": model, "problem": problem,
            "indexed": os.path.exists(INDEX_PATH)}


@app.post("/api/ask", status_code=202)
def ask(body: Question):
    question = body.question.strip()
    if len(question) < 3:
        raise HTTPException(422, "Type a question first.")
    try:
        model = llm.resolve_model(llm.resolve_provider())
    except llm.LLMError as e:
        raise HTTPException(422, str(e))
    job_id = uuid.uuid4().hex
    jobs[job_id] = job = {"stage": "waiting", "model": model}
    while len(jobs) > MAX_JOBS:
        jobs.popitem(last=False)
    threading.Thread(target=run_job, args=(job, question), daemon=True).start()
    return {"id": job_id}


@app.get("/api/ask/{job_id}")
def progress(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "That question is no longer available. Ask it again.")
    snapshot = dict(jobs[job_id])
    if snapshot["stage"] != "waiting":
        return snapshot
    with building_lock:
        snapshot.update(building)
    return snapshot


if __name__ == "__main__":
    import uvicorn

    llm.load_env_file()
    if os.path.exists(INDEX_PATH):
        threading.Thread(target=preload, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8502")), access_log=False)
