"""LLM access for the live pipeline, plus the parsers for the evaluation judge.

``generate`` sends one prompt to either the Anthropic API or a local Ollama model, chosen by
``resolve_provider``. Failures raise ``LLMError`` with a message fit to show the user.

The published results in ``results/`` came from an earlier version that called Claude Haiku
through the Claude Code CLI, so live answers will not match them word for word.

No heavy ML imports here, so it is safe to unit-test on a clean checkout.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from typing import Optional

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
DEFAULT_OLLAMA_MODEL = "gemma4:12b"

# Costs are representative 2026 API token prices (~250 in / ~120 out per RAG-gen call),
# NOT the CLI's wall-clock — see the README "honest reporting" note. Used only for the
# cost-per-1k column in the head-to-head tables.
COST_PER_CALL_USD = {
    "haiku": 0.0006,   # $1/MTok in,  $5/MTok out
    "opus": 0.0090,    # $15/MTok in, $75/MTok out
    "codex": 0.0500,   # codex agent overhead ~25k tokens/call
}


class LLMError(RuntimeError):
    """The generator is not set up, or its request failed. The message says what to do."""


SETUP_HELP = ("No LLM is set up. Either add ANTHROPIC_API_KEY to a .env file in the project folder and "
              f"restart, or install Ollama (https://ollama.com) and run: ollama pull {DEFAULT_OLLAMA_MODEL}")
ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


def load_env_file(path: str = ENV_PATH) -> None:
    """Read settings from ``.env``. Variables already set in the shell win."""
    from dotenv import load_dotenv

    load_dotenv(path)


def _ollama_url() -> str:
    host = (os.environ.get("OLLAMA_HOST") or "127.0.0.1").rstrip("/")
    if "://" not in host:
        if host.count(":") > 1 and not host.startswith("["):
            host = f"[{host}]"
        host = f"http://{host}" if re.search(r":\d+$", host) else f"http://{host}:11434"
    return host


def _ollama_is_running() -> bool:
    try:
        with urllib.request.urlopen(f"{_ollama_url()}/api/version", timeout=2):
            return True
    except (OSError, ValueError):
        return False


def resolve_provider() -> str:
    """``LLM_PROVIDER`` if set, else Anthropic when a key is present, else a running Ollama."""
    provider = os.environ.get("LLM_PROVIDER", "auto").strip().lower() or "auto"
    if provider in ("anthropic", "ollama"):
        return provider
    if provider != "auto":
        raise LLMError(f"LLM_PROVIDER must be auto, anthropic or ollama, not {provider!r}.")
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if _ollama_is_running():
        return "ollama"
    raise LLMError(SETUP_HELP)


def resolve_model(provider: str, model: Optional[str] = None) -> str:
    if model:
        return model
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL
    return os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL


def generate(prompt: str, model: Optional[str] = None, timeout: int = 180) -> str:
    """Send one prompt to the configured LLM and return its text. Raises ``LLMError``."""
    provider = resolve_provider()
    call = _call_anthropic if provider == "anthropic" else _call_ollama
    text = call(prompt, resolve_model(provider, model), timeout).strip()
    if not text:
        raise LLMError("The LLM returned an empty answer. Try again.")
    return text


def check(model: Optional[str] = None) -> None:
    """Make one tiny request, so setup problems show up before any slow work."""
    generate("Reply with OK.", model)


def _call_anthropic(prompt: str, model: str, timeout: int) -> str:
    try:
        import anthropic
    except ImportError as e:
        raise LLMError("The Anthropic SDK is missing. Run: pip install anthropic") from e
    try:
        response = anthropic.Anthropic(timeout=timeout, max_retries=1).messages.create(
            model=model, max_tokens=8192, messages=[{"role": "user", "content": prompt}])
    except TypeError as e:
        raise LLMError("No Anthropic API key found. Add ANTHROPIC_API_KEY to .env and restart.") from e
    except anthropic.AuthenticationError as e:
        raise LLMError("Anthropic rejected the API key. Check ANTHROPIC_API_KEY in .env and restart.") from e
    except anthropic.NotFoundError as e:
        raise LLMError(f"Anthropic has no model named {model!r}.") from e
    except anthropic.RateLimitError as e:
        raise LLMError("Anthropic rate limit reached. Wait a moment and try again.") from e
    except anthropic.APIStatusError as e:
        raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
    except anthropic.APITimeoutError as e:
        raise LLMError(f"Anthropic took longer than {timeout}s. Try again.") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("Could not reach the Anthropic API. Check your connection.") from e
    except anthropic.AnthropicError as e:
        raise LLMError(f"Anthropic client error: {e}") from e
    if response.stop_reason == "refusal":
        raise LLMError("The model declined to answer this question.")
    if response.stop_reason == "max_tokens":
        raise LLMError("The answer was cut off at the token limit. Try again.")
    return "".join(b.text for b in response.content if b.type == "text")


def _call_ollama(prompt: str, model: str, timeout: int) -> str:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "stream": False, "think": False}).encode()
    request = urllib.request.Request(f"{_ollama_url()}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return json.load(r).get("message", {}).get("content", "")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise LLMError(f"Ollama does not have {model!r}. Run: ollama pull {model} "
                           f"(or set OLLAMA_MODEL to one you have)") from e
        raise LLMError(f"Ollama error {e.code}: {e.read().decode(errors='replace')[:200]}") from e
    except TimeoutError as e:
        raise LLMError(f"Ollama took longer than {timeout}s. Try a smaller model.") from e
    except (OSError, ValueError) as e:
        raise LLMError(f"Could not reach Ollama at {_ollama_url()}. Is it running?") from e


def call_codex(prompt: str, timeout: int = 180) -> str:
    """Run the Codex (GPT) CLI read-only. Slices the response out of the session wrapper.

    Codex echoes session metadata around the answer; the real text sits between the last
    ``codex\\n`` marker and the ``tokens used`` footer. Longer default timeout because the
    codex agent loop is slower than Claude's print mode.
    """
    try:
        r = subprocess.run(
            ["codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "-"],
            input=prompt, capture_output=True, text=True, timeout=timeout,
        )
        out = r.stdout
        if "tokens used" in out:
            out = out.rsplit("tokens used", 1)[0]
        if "codex\n" in out:
            out = out.rsplit("codex\n", 1)[-1]
        return out.strip() or "__ERROR__empty"
    except Exception as e:
        return "__ERROR__" + str(e)[:80]


def is_error(text: Optional[str]) -> bool:
    return (text is None) or text.startswith("__ERROR__")


# ---------------------------------------------------------------------------
# Parsers — both are pure functions over a string, so they unit-test with no CLI.
# ---------------------------------------------------------------------------

_CITE = re.compile(r"\[(d\d+(?:\s*,\s*d\d+)*)\]")


def citation_grounding(answer: str, n_ctx: int) -> Optional[float]:
    """Fraction of ``[d1]`` or ``[d1, d2]`` citations that point at a passage actually in the window.

    Returns ``None`` when the answer emits no citation at all (excluded from the mean
    rather than scored 0 — a closed-book answer legitimately cites nothing).
    """
    cites = [n for group in _CITE.findall(answer or "") for n in re.findall(r"\d+", group)]
    if not cites:
        return None
    ok = sum(1 for x in cites if 1 <= int(x) <= n_ctx)
    return ok / len(cites)


def parse_judge(raw: Optional[str]) -> Optional[dict]:
    """Parse the strict-JSON RAGAS judge response into ``{claims, subquestions, correctness}``.

    Strips an optional ```` ```json ```` fence, then takes the outermost ``{...}`` span so a
    chatty judge that prepends prose still parses. Returns ``None`` on any malformed output;
    callers drop those from the metric means and report a parse-success rate instead.
    """
    if is_error(raw):
        return None
    t = raw.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*", "", t).strip().rstrip("`").strip()
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b < 0:
        return None
    try:
        o = json.loads(t[a:b + 1])
    except Exception:
        return None
    claims = [cl for cl in o.get("claims", [])
              if isinstance(cl, dict) and "supported_by_context" in cl]
    subq = [s for s in o.get("subquestions", []) if isinstance(s, str) and s.strip()][:3]
    corr = o.get("correctness", "UNKNOWN")
    if corr not in {"SUPPORTED", "PARTIAL", "CONTRADICT", "UNKNOWN"}:
        corr = "UNKNOWN"
    return dict(claims=claims, subquestions=subq, correctness=corr)


# Maps the judge's categorical correctness onto the [0,1] scale used in every results table
# (Phase 6 convention: PARTIAL is half credit, an UNKNOWN/refusal scores 0).
CORRECTNESS_SCORE = {"SUPPORTED": 1.0, "PARTIAL": 0.5, "CONTRADICT": 0.0, "UNKNOWN": 0.0}


def faithfulness(parsed: Optional[dict]) -> Optional[float]:
    """RAGAS faithfulness = fraction of atomic claims entailed by the context.

    ``None`` when there are no claims to score (e.g. a closed-book / refused answer), so it
    is excluded from the mean rather than counted as a perfect or zero score.
    """
    if not parsed:
        return None
    claims = parsed.get("claims", [])
    if not claims:
        return None
    return sum(1 for c in claims if c.get("supported_by_context")) / len(claims)
