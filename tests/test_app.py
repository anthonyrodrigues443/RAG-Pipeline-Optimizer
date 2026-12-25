import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as web
from src import llm


@pytest.fixture
def client(monkeypatch):
    web.jobs.clear()
    monkeypatch.setattr(llm, "resolve_provider", lambda: "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "test-model")
    return TestClient(web.app)


class FakePipeline:
    corpus = SimpleNamespace(
        retriever=SimpleNamespace(encode_query=lambda texts: None),
        doc_text=lambda doc_id, words: {"42": "a post that goes on", "43": "a whole post"}[doc_id])

    def __init__(self, error=None):
        self.error = error

    def answer(self, question, condition, on_stage):
        on_stage("searching")
        if self.error:
            raise self.error
        on_stage("writing", [("d1", "42", "a post"), ("d2", "43", "a whole post")])
        return type("R", (), {"answer": "Yes [d1].", "latency_s": 1.0})()


def ask(client):
    return client.post("/api/ask", json={"question": "Is this a test?"}).json()["id"]


def wait_for(client, job_id, *stages):
    for _ in range(200):
        job = client.get(f"/api/ask/{job_id}").json()
        if job["stage"] in stages:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job never reached {stages}")


def finish(client):
    return wait_for(client, ask(client), "done", "error")


def test_page_and_saved_examples_load(client):
    assert "Ask a money question" in client.get("/").text
    data = client.get("/api/start").json()
    assert len(data["examples"]) == 3
    assert data["scores"]["adversarial"] < data["scores"]["closed_book"] < data["scores"]["hydeN"]


def test_live_question_returns_answer_and_sources(client, monkeypatch):
    monkeypatch.setattr(web, "pipeline", FakePipeline())
    job = finish(client)
    assert job["answer"] == "Yes [d1]."
    assert job["model"] == "test-model"
    assert job["sources"] == [{"label": "d1", "text": "a post", "cut": True},
                              {"label": "d2", "text": "a whole post", "cut": False}]


@pytest.mark.parametrize("error, shown", [
    (llm.LLMError("Start Ollama."), "Start Ollama."),
    (RuntimeError("secret detail"), "Something went wrong"),
])
def test_failures_are_reported_plainly(client, monkeypatch, error, shown):
    monkeypatch.setattr(web, "pipeline", FakePipeline(error))
    job = finish(client)
    assert job["error"].startswith(shown)
    assert "secret detail" not in job["error"]


def test_bad_requests(client, monkeypatch):
    assert client.post("/api/ask", json={"question": "    "}).status_code == 422
    assert client.get("/api/ask/missing").status_code == 404

    def missing():
        raise llm.LLMError("No LLM found.")
    monkeypatch.setattr(llm, "resolve_provider", missing)
    reply = client.post("/api/ask", json={"question": "Is this a test?"})
    assert (reply.status_code, reply.json()["detail"]) == (422, "No LLM found.")


def test_index_loads_once_and_a_failed_load_can_be_retried(monkeypatch):
    warmed = []
    corpus = SimpleNamespace(retriever=SimpleNamespace(encode_query=warmed.append))
    monkeypatch.setattr(web, "pipeline", None)

    def broken(*args, **kwargs):
        raise OSError("no network")
    monkeypatch.setattr(web, "load_corpus", broken)
    web.preload()
    assert web.pipeline is None

    monkeypatch.setattr(web, "load_corpus", lambda *args, **kwargs: corpus)
    web.preload()
    web.preload()
    assert web.pipeline.corpus is corpus
    assert len(warmed) == 1


@pytest.fixture
def fresh_clone(monkeypatch, tmp_path):
    log, release = [], threading.Event()

    def load(*args, progress, **kwargs):
        log.append("build")
        progress(2, 5)
        release.wait(5)

    monkeypatch.setattr(web, "pipeline", None)
    monkeypatch.setattr(web, "INDEX_PATH", str(tmp_path / "missing.npy"))
    monkeypatch.setattr(web, "load_corpus", load)
    monkeypatch.setattr(web, "RAGPipeline", lambda corpus: FakePipeline())
    return SimpleNamespace(log=log, release=release)


def test_first_build_shows_its_progress_to_every_question(client, monkeypatch, fresh_clone):
    monkeypatch.setattr(llm, "generate", lambda *args: fresh_clone.log.append("llm"))
    ids = [ask(client), ask(client)]
    for job_id in ids:
        job = wait_for(client, job_id, "indexing")
        assert (job["done"], job["total"]) == (2, 5)
    fresh_clone.release.set()
    for job_id in ids:
        assert wait_for(client, job_id, "done", "error")["answer"] == "Yes [d1]."
    assert fresh_clone.log == ["llm", "build"]
    assert web.building == {}


def test_llm_problem_is_reported_before_the_first_build(client, monkeypatch, fresh_clone):
    def broken(*args):
        raise llm.LLMError("Pull the model.")
    monkeypatch.setattr(llm, "generate", broken)
    assert finish(client)["error"] == "Pull the model."
    assert fresh_clone.log == []
