"""Provider choice and the Ollama call, against a local stub server. No real LLM."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src import llm


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("LLM_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "OLLAMA_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")


@pytest.fixture
def ollama(monkeypatch):
    state = {"status": 200, "reply": {"message": {"content": " an answer [d1] "}}, "seen": []}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self._send(200, {"version": "0"})

        def do_POST(self):
            state["seen"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._send(state["status"], state["reply"])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{server.server_port}")
    yield state
    server.shutdown()
    server.server_close()


def test_nothing_configured_says_what_to_do():
    with pytest.raises(llm.LLMError, match="ANTHROPIC_API_KEY.*ollama pull"):
        llm.resolve_provider()


def test_api_key_wins_over_ollama_unless_overridden(ollama, monkeypatch):
    assert llm.resolve_provider() == "ollama"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert llm.resolve_provider() == "anthropic"
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert llm.resolve_provider() == "ollama"


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(llm.LLMError, match="auto, anthropic or ollama"):
        llm.resolve_provider()


def test_model_precedence(monkeypatch):
    assert llm.resolve_model("ollama") == llm.DEFAULT_OLLAMA_MODEL
    monkeypatch.setenv("OLLAMA_MODEL", "small")
    assert llm.resolve_model("ollama") == "small"
    assert llm.resolve_model("ollama", "explicit") == "explicit"


def test_ollama_answer(ollama):
    assert llm.generate("question") == "an answer [d1]"
    assert ollama["seen"][0]["messages"] == [{"role": "user", "content": "question"}]


def test_ollama_missing_model_names_the_fix(ollama):
    ollama["status"] = 404
    with pytest.raises(llm.LLMError, match="ollama pull gemma4:12b"):
        llm.generate("question")


def test_empty_answer_is_an_error(ollama):
    ollama["reply"] = {"message": {"content": ""}}
    with pytest.raises(llm.LLMError, match="empty"):
        llm.generate("question")


def test_ollama_down_is_an_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    with pytest.raises(llm.LLMError, match="Is it running"):
        llm.generate("question")
