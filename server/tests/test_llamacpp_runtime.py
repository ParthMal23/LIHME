import pytest

from lihme.config import load_settings
from lihme.runtime.base import ChatMessage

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


def test_prefix_roundtrip(rt, tmp_path):
    prefix = [ChatMessage("system", "You are a terse assistant.")]
    n = rt.save_prefix(prefix, tmp_path / "p.bin")
    assert n > 0
    q = prefix + [ChatMessage("user", "Name one colour.")]
    kw = {"max_tokens": 8, "temperature": 0.0}
    base = "".join(rt.stream_chat(q, **kw))
    assert rt.load_prefix(tmp_path / "p.bin") == n
    assert "".join(rt.stream_chat(q, **kw)) == base
