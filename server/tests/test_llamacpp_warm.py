"""Real-model checks for review finding C1: cancel latency in prefill and warm chat state."""

import threading
import time

import pytest

from lihme.runtime import llamacpp

from lihme.config import load_settings
from lihme.consolidate.extract import CANDIDATE_SCHEMA, SYSTEM_PROMPT
from lihme.runtime.base import Cancelled, ChatMessage, JsonOutputError

pytestmark = pytest.mark.slow

HISTORY = " ".join(f"Note {i}: I spent the afternoon reading about rivers, maps and old trains." for i in range(40))


@pytest.fixture(scope="module")
def rt():
    pytest.importorskip("llama_cpp")
    s = load_settings(env={})
    if not (s.chat_model_path.exists() and s.embed_model_path.exists()):
        pytest.skip("GGUF models missing; run `lihme fetch-models`")
    from lihme.runtime.llamacpp import LlamaCppRuntime

    return LlamaCppRuntime(s)


def _extract_msgs(text):
    return [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", f"Today is 2026-10-31.\n[1] {text}")]


def test_complete_json_samples_after_one_token_eval(rt, monkeypatch):
    """Sliced prefill must leave exactly the last prompt token for create_chat_completion."""
    evals: list[int] = []
    marks: list[int] = []
    real_eval, real_prefill = rt._chat.eval, llamacpp._prefill
    monkeypatch.setattr(rt._chat, "eval", lambda toks: (evals.append(len(toks)), real_eval(toks))[1])

    def prefill(llm, tokens, cancel, *a):
        real_prefill(llm, tokens, cancel, *a)
        marks.append(len(evals))

    monkeypatch.setattr(llamacpp, "_prefill", prefill)
    rt._chat.reset()
    try:
        rt.complete_json(_extract_msgs("I play the cello."), CANDIDATE_SCHEMA, max_tokens=16)
    except JsonOutputError:
        pass
    assert marks and evals[marks[0]] == 1, (marks, evals[:6])


def test_cancel_during_prefill_is_prompt(rt):
    msgs = _extract_msgs(HISTORY)
    n = len(rt._render_tokens(msgs, generation_prompt=True))
    rt._chat.reset()
    ev = threading.Event()
    threading.Timer(2.0, ev.set).start()
    t0 = time.perf_counter()
    with pytest.raises(Cancelled):
        rt.complete_json(msgs, CANDIDATE_SCHEMA, max_tokens=64, cancel=ev)
    latency = time.perf_counter() - t0 - 2.0
    print(f"\nC1 prefill-cancel: prompt {n} tokens, cancel latency {latency:.2f} s")
    assert latency < 10


def test_foreground_resumes_warm_after_background(rt):
    conv = [ChatMessage("system", "You are a helpful assistant."), ChatMessage("user", HISTORY + " Summarise in one line.")]
    rt._chat.reset()
    t0 = time.perf_counter()
    reply = "".join(rt.stream_chat(conv, max_tokens=16, temperature=0.0))
    cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    try:  # only the KV overwrite matters here; a short max_tokens may truncate the JSON
        rt.complete_json(_extract_msgs("I moved to Lisbon last month and I play the cello."), CANDIDATE_SCHEMA,
                         max_tokens=64)
    except JsonOutputError:
        pass
    bg = time.perf_counter() - t0
    t0 = time.perf_counter()
    rt._snapshot()
    snap = time.perf_counter() - t0

    nxt = [*conv, ChatMessage("assistant", reply), ChatMessage("user", "And one word for it?")]
    full = len(rt._render_tokens(nxt, generation_prompt=True))
    evals: list[int] = []
    real_eval = rt._chat.eval
    rt._chat.eval = lambda toks: (evals.append(len(toks)), real_eval(toks))[1]
    try:
        t0 = time.perf_counter()
        stream = rt.stream_chat(nxt, max_tokens=8, temperature=0.0)
        next(stream)
        ttft = time.perf_counter() - t0
        list(stream)
    finally:
        del rt._chat.eval
    print(f"\nC1 warm: first foreground {cold:.1f} s, background call {bg:.1f} s, snapshot {snap:.2f} s; "
          f"next prompt {full} tokens, prompt-eval {evals[0]} tokens, TTFT {ttft:.2f} s")
    assert evals[0] < 40
