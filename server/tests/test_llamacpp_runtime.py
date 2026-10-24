import threading

import pytest

from lihme.config import load_settings
from lihme.runtime.base import Cancelled, ChatMessage, NotSupported

pytestmark = pytest.mark.slow

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["answer"],
}


@pytest.fixture(scope="module")
def rt():
    pytest.importorskip("llama_cpp")
    s = load_settings(env={})
    if not (s.chat_model_path.exists() and s.embed_model_path.exists()):
        pytest.skip("GGUF models missing; run `lihme fetch-models`")
    from lihme.runtime.llamacpp import LlamaCppRuntime

    return LlamaCppRuntime(s)


def _msgs(text):
    return [ChatMessage("user", text)]


def test_stream_chat_returns_text(rt):
    out = "".join(rt.stream_chat(_msgs("Say hello"), max_tokens=24, temperature=0.0))
    assert out.strip()


def test_complete_json_matches_schema(rt):
    for _ in range(20):
        r = rt.complete_json(_msgs("Is the sky blue? Answer yes or no."), SCHEMA, max_tokens=32)
        assert r["answer"] in ("yes", "no")


def test_embed_dims_and_norm(rt):
    vecs = rt.embed(["hello world", "another"], "document")
    assert len(vecs) == 2 and len(vecs[0]) == rt.embed_dims == 768
    assert sum(x * x for x in vecs[0]) == pytest.approx(1.0, abs=1e-4)


def test_stream_chat_cancel(rt):
    ev = threading.Event()
    gen = rt.stream_chat(_msgs("Count from 1 to 50"), max_tokens=64, temperature=0.0, cancel=ev)
    next(gen)
    ev.set()
    with pytest.raises(Cancelled):
        list(gen)


def test_prefix_roundtrip(rt, tmp_path):
    prefix = [ChatMessage("system", "You are a terse assistant.")]
    q = prefix + [ChatMessage("user", "Name one colour.")]
    kw = {"max_tokens": 8, "temperature": 0.0}
    path = tmp_path / "p.bin"

    rt._chat.reset()
    cold = "".join(rt.stream_chat(q, **kw))

    n = rt.save_prefix(prefix, path)
    assert n > 0
    print("state file bytes:", path.stat().st_size)
    rt._chat.reset()
    assert rt._chat.n_tokens == 0
    assert rt.load_prefix(path) == n
    assert rt._chat.n_tokens == n

    # The prefix must be a true token prefix of the real follow-up prompt.
    text = ("<|im_start|>system" + "\n" + "You are a terse assistant.<|im_end|>" + "\n"
            + "<|im_start|>user" + "\n" + "Name one colour.<|im_end|>" + "\n"
            + "<|im_start|>assistant" + "\n")
    full = rt._chat.tokenize(text.encode(), add_bos=False, special=True)
    assert list(rt._chat.input_ids[:n]) == full[:n]

    # Generation reuses the n cached tokens: only the remainder is evaluated.
    evaluated = []
    orig = rt._chat.eval
    rt._chat.eval = lambda toks: (evaluated.append(len(toks)), orig(toks))[1]
    try:
        warm = "".join(rt.stream_chat(q, **kw))
    finally:
        del rt._chat.eval
    assert evaluated[0] == len(full) - n
    assert warm == cold


def test_load_prefix_rejects_mismatch(rt, tmp_path):
    path = tmp_path / "p.bin"
    rt.save_prefix([ChatMessage("system", "x")], path)
    old = rt._n_ctx
    rt._n_ctx = old + 1
    try:
        with pytest.raises(NotSupported):
            rt.load_prefix(path)
    finally:
        rt._n_ctx = old
