import json
import os
import threading

import pytest
from fastapi.testclient import TestClient

from lihme.app import create_app
from lihme.runtime.base import RuntimeFailure
from lihme.runtime.fake import FakeRuntime
from lihme.store.db import connect

BODY = {"model": "x", "messages": [{"role": "user", "content": "Where do I live now?"}]}


def client_for(settings, runtime):
    return TestClient(create_app(settings, runtime))


def sse(resp):
    return [ln[len("data: "):] for ln in resp.iter_lines() if ln.startswith("data: ")]


def test_non_stream_reply(seeded_settings):
    rt = FakeRuntime(chat_replies=["You live in Pune"])
    with client_for(seeded_settings, rt) as c:
        r = c.post("/v1/chat/completions", json=BODY)
    j = r.json()
    assert r.status_code == 200
    assert j["object"] == "chat.completion" and j["id"].startswith("chatcmpl-")
    assert j["model"] == "lihme" and isinstance(j["created"], int)
    assert j["choices"][0]["message"] == {"role": "assistant", "content": "You live in Pune"}
    assert j["choices"][0]["finish_reason"] == "stop"
    assert j["usage"]["completion_tokens"] == 4 and j["usage"]["prompt_tokens"] > 0


def test_stream_sse_format(seeded_settings):
    rt = FakeRuntime(chat_replies=["You live in Pune"])
    with client_for(seeded_settings, rt) as c:
        with c.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            events = sse(r)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert all(ch["object"] == "chat.completion.chunk" for ch in chunks)
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks) == "You live in Pune"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_recall_injected(seeded_settings):
    rt = FakeRuntime(chat_replies=["ok"])
    with client_for(seeded_settings, rt) as c:
        c.post("/v1/chat/completions", json=BODY)
    sent = next(a for name, a in rt.calls if name == "stream_chat")[0]
    assert any(m.role == "system" and "Pune" in m.content for m in sent)


def test_model_field_ignored(seeded_settings):
    with client_for(seeded_settings, FakeRuntime()) as c:
        r = c.post("/v1/chat/completions", json={**BODY, "model": "gpt-4"})
    assert r.status_code == 200


def test_concurrent_requests_serialized(seeded_settings):
    rt = FakeRuntime(chat_replies=["one one one one one", "two two two two two"], token_delay=0.01)
    results = {}
    with client_for(seeded_settings, rt) as c:
        def go(name, text):
            body = {"messages": [{"role": "user", "content": text}], "stream": False}
            results[name] = c.post("/v1/chat/completions", json=body).json()

        ts = [threading.Thread(target=go, args=(n, t)) for n, t in (("a", "first q"), ("b", "second q"))]
        [t.start() for t in ts]
        [t.join(timeout=20) for t in ts]
    got = sorted(results[k]["choices"][0]["message"]["content"] for k in "ab")
    assert got == ["one one one one one", "two two two two two"]


def test_reply_logged_as_turn(seeded_settings):
    rt = FakeRuntime(chat_replies=["You live in Pune"])
    with client_for(seeded_settings, rt) as c:
        c.post("/v1/chat/completions", json=BODY, headers={"User-Agent": "pytest-client"})
    conn = connect(seeded_settings.db_path)
    rows = conn.execute(
        "SELECT t.role, t.content FROM turns t JOIN sessions s ON s.id = t.session_id "
        "WHERE s.client = 'pytest-client' ORDER BY t.id").fetchall()
    conn.close()
    assert [(r["role"], r["content"]) for r in rows] == [
        ("user", "Where do I live now?"), ("assistant", "You live in Pune")]


def test_models_and_health(settings):
    with client_for(settings, FakeRuntime()) as c:
        assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["lihme", "fake"]
        assert c.get("/health").status_code == 200


@pytest.mark.parametrize("body", [
    {"messages": []},
    {},
    {"messages": [{"role": "wizard", "content": "hi"}]},
    {"messages": [{"role": "system", "content": "only system"}]},
])
def test_validation_errors_are_400(settings, body):
    with client_for(settings, FakeRuntime()) as c:
        r = c.post("/v1/chat/completions", json=body)
    assert r.status_code == 400
    assert r.json()["error"]["message"]


def test_content_parts_joined(settings):
    rt = FakeRuntime()
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {"url": "x"}},
        {"type": "text", "text": "world"}]}]}
    with client_for(settings, rt) as c:
        assert c.post("/v1/chat/completions", json=body).status_code == 200
    sent = next(a for name, a in rt.calls if name == "stream_chat")[0]
    assert sent[-1].content == "hello world"


class Failing(FakeRuntime):
    def __init__(self, after_first=False):
        super().__init__()
        self.after_first = after_first

    def stream_chat(self, *a, **k):
        if self.after_first:
            yield "partial"
        raise RuntimeFailure("model exploded")


@pytest.mark.parametrize("stream", [False, True])
def test_failure_before_first_token_is_502(settings, stream):
    with client_for(settings, Failing()) as c:
        r = c.post("/v1/chat/completions", json={**BODY, "stream": stream})
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "runtime_error"
    assert "model exploded" in r.json()["error"]["message"]


def test_failure_mid_stream_sends_error_event(settings):
    with client_for(settings, Failing(after_first=True)) as c:
        with c.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}) as r:
            events = sse(r)
    assert events[-1] == "[DONE]"
    assert json.loads(events[-2])["error"]["type"] == "runtime_error"


def test_serve_lock_written_and_removed(settings):
    lock = settings.data_dir / "serve.lock"
    app = create_app(settings, FakeRuntime())
    assert not lock.exists()
    with TestClient(app):
        assert lock.read_text().strip() == str(os.getpid())
    assert not lock.exists()


def test_stale_serve_lock_overwritten(settings):
    lock = settings.data_dir / "serve.lock"
    lock.write_text("999999")
    with TestClient(create_app(settings, FakeRuntime())):
        assert lock.read_text().strip() == str(os.getpid())
