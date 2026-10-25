import asyncio
import gc
import json
import os
import subprocess
import sys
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


def test_live_serve_lock_refuses_start_and_is_kept(settings):
    lock = settings.data_dir / "serve.lock"
    lock.write_text(str(os.getpid()))  # another "instance" that is alive
    with pytest.raises(RuntimeError, match="another lihme server"):
        with TestClient(create_app(settings, FakeRuntime())):
            pass
    assert lock.read_text() == str(os.getpid())


def test_shutdown_keeps_lock_it_does_not_own(settings):
    lock = settings.data_dir / "serve.lock"
    with TestClient(create_app(settings, FakeRuntime())):
        lock.write_text("424242")
    assert lock.read_text() == "424242"


def test_stale_serve_lock_overwritten(settings):
    lock = settings.data_dir / "serve.lock"
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    lock.write_text(str(proc.pid))  # a pid that has exited
    with TestClient(create_app(settings, FakeRuntime())):
        assert lock.read_text().strip() == str(os.getpid())


def asgi_scope(spec):
    return {"type": "http", "asgi": {"version": "3.0", "spec_version": spec},
            "http_version": "1.1", "method": "POST", "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 2),
            "scheme": "http", "root_path": "", "state": {}}


@pytest.mark.parametrize("mid_stream", [False, True])
@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_disconnect_releases_gate_without_gc(settings, mid_stream, spec):
    rt = FakeRuntime(chat_replies=["a b c d e f g h"] * 2, token_delay=0.02)
    app = create_app(settings, rt)
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
    queue = [{"type": "http.request", "body": body, "more_body": False}]
    bodies = []

    async def receive():
        if queue:
            return queue.pop(0)
        if not mid_stream:
            return {"type": "http.disconnect"}
        await asyncio.sleep(3600)

    async def send(message):
        if message["type"] == "http.response.body":
            bodies.append(message)
            if not mid_stream or len(bodies) >= 2:
                raise OSError("client gone")

    async def drive():
        try:
            await app(asgi_scope(spec), receive, send)
        except BaseException:
            pass

    gc.disable()
    try:
        asyncio.run(drive())
        assert app.state.lihme.gate._held is False
        with app.state.lihme.gate.foreground():  # would block forever if still held
            pass
    finally:
        gc.enable()


class Counting(FakeRuntime):
    active = 0
    peak = 0

    def stream_chat(self, *a, **k):
        type(self).active += 1
        type(self).peak = max(type(self).peak, type(self).active)
        try:
            yield from super().stream_chat(*a, **k)
        finally:
            type(self).active -= 1


def test_overlapping_stream_requests_never_overlap_in_model(seeded_settings):
    rt = Counting(chat_replies=["w1 w2 w3 w4 w5 w6", "x1 x2 x3 x4 x5 x6"], token_delay=0.02)
    texts = {}
    with client_for(seeded_settings, rt) as c:
        def go(name, q):
            with c.stream("POST", "/v1/chat/completions", json={
                    "messages": [{"role": "user", "content": q}], "stream": True}) as r:
                texts[name] = "".join(
                    json.loads(e)["choices"][0]["delta"].get("content", "")
                    for e in sse(r) if e != "[DONE]")

        ts = [threading.Thread(target=go, args=(n, q)) for n, q in (("a", "q one"), ("b", "q two"))]
        [t.start() for t in ts]
        [t.join(timeout=20) for t in ts]
    assert Counting.peak == 1
    assert sorted(texts.values()) == ["w1 w2 w3 w4 w5 w6", "x1 x2 x3 x4 x5 x6"]


def test_roles_developer_tool_and_empty_assistant(settings):
    rt = FakeRuntime()
    body = {"messages": [
        {"role": "developer", "content": "be brief"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "result"},
        {"role": "user", "content": "again"}]}
    with client_for(settings, rt) as c:
        assert c.post("/v1/chat/completions", json=body).status_code == 200
    sent = next(a for name, a in rt.calls if name == "stream_chat")[0]
    assert [(m.role, m.content) for m in sent[1:]] == [
        ("system", "be brief"), ("user", "hi"), ("user", "again")]


@pytest.mark.parametrize("extra", [{"max_tokens": 0}, {"max_tokens": -5}, {"max_tokens": "x"},
                                   {"temperature": 3}, {"temperature": -0.1}])
def test_bad_numeric_params_are_400(settings, extra):
    with client_for(settings, FakeRuntime()) as c:
        r = c.post("/v1/chat/completions", json={**BODY, **extra})
    assert r.status_code == 400


def test_unexpected_pre_token_error_is_500(settings):
    class Bug(FakeRuntime):
        def stream_chat(self, *a, **k):
            raise ValueError("bug")
            yield ""

    with client_for(settings, Bug()) as c:
        r = c.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 500 and r.json()["error"]["type"] == "server_error"


def test_overflowing_max_tokens_is_400(settings):
    with client_for(settings, FakeRuntime()) as c:
        r = c.post("/v1/chat/completions", content='{"messages":[{"role":"user","content":"hi"}],'
                                                   '"max_tokens":1e400}',
                   headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_huge_max_tokens_is_clamped_to_n_ctx(settings, monkeypatch):
    seen = []

    def spy(state, req):
        seen.append(req.max_tokens)
        return iter(["ok"])

    monkeypatch.setattr("lihme.api.common.handle_chat", spy)
    with client_for(settings, FakeRuntime()) as c:
        r = c.post("/v1/chat/completions", json={**BODY, "max_tokens": 10**400})
    assert r.status_code == 200 and seen == [settings.n_ctx]
