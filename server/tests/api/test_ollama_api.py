import asyncio
import gc
import json
import re

import pytest
from fastapi.testclient import TestClient

from lihme.app import create_app
from lihme.runtime.base import RuntimeFailure
from lihme.runtime.fake import FakeRuntime
from lihme.store.db import connect

CHAT = {"model": "x", "messages": [{"role": "user", "content": "Where do I live now?"}]}
RFC3339 = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z$")


def client_for(settings, runtime):
    return TestClient(create_app(settings, runtime))


def lines(resp):
    return [json.loads(ln) for ln in resp.iter_lines() if ln]


def test_api_chat_ndjson(seeded_settings):
    rt = FakeRuntime(chat_replies=["You live in Pune"])
    with client_for(seeded_settings, rt) as c:
        with c.stream("POST", "/api/chat", json=CHAT) as r:  # stream defaults to true
            assert r.headers["content-type"].startswith("application/x-ndjson")
            objs = lines(r)
    assert all(o["model"] == "lihme" and RFC3339.match(o["created_at"]) for o in objs)
    assert all(o["message"]["role"] == "assistant" for o in objs)
    assert [o["done"] for o in objs] == [False] * (len(objs) - 1) + [True]
    assert "".join(o["message"]["content"] for o in objs) == "You live in Pune"
    assert objs[-1]["message"]["content"] == "" and objs[-1]["done_reason"] == "stop"


def test_stream_defaults_to_true_and_false_is_honoured(settings):
    with client_for(settings, FakeRuntime(chat_replies=["a b c", "a b c"])) as c:
        assert len(c.post("/api/chat", json=CHAT).text.strip().split("\n")) > 1
        one = c.post("/api/chat", json={**CHAT, "stream": False})
    assert one.headers["content-type"].startswith("application/json")
    j = one.json()
    assert j["done"] is True and j["message"] == {"role": "assistant", "content": "a b c"}
    assert j["done_reason"] == "stop" and RFC3339.match(j["created_at"])


def test_api_generate_non_stream(seeded_settings):
    rt = FakeRuntime(chat_replies=["You live in Pune"])
    body = {"model": "x", "prompt": "Where do I live now?", "system": "be brief", "stream": False}
    with client_for(seeded_settings, rt) as c:
        j = c.post("/api/generate", json=body).json()
    assert j["response"] == "You live in Pune" and j["done"] is True and j["model"] == "lihme"
    sent = next(a for name, a in rt.calls if name == "stream_chat")[0]
    assert ("system", "be brief") in [(m.role, m.content) for m in sent]
    assert sent[-1].role == "user" and sent[-1].content == "Where do I live now?"


def test_json_body_without_content_type_and_bad_json(settings):
    with client_for(settings, FakeRuntime(chat_replies=["ok"])) as c:
        good = c.post("/api/chat", content=json.dumps({**CHAT, "stream": False}),
                      headers={"Content-Type": "application/x-www-form-urlencoded"})
        bad = c.post("/api/chat", content="not json")
    assert good.json()["message"]["content"] == "ok"
    assert bad.status_code == 400 and isinstance(bad.json()["error"], str)


def test_api_generate_stream(settings):
    with client_for(settings, FakeRuntime(chat_replies=["x y"])) as c:
        with c.stream("POST", "/api/generate", json={"prompt": "hi"}) as r:
            objs = lines(r)
    assert "".join(o["response"] for o in objs) == "x y"
    assert objs[-1]["done"] is True and objs[-1]["response"] == "" and "message" not in objs[-1]


def test_api_tags_lists_lihme(settings):
    with client_for(settings, FakeRuntime()) as c:
        models = c.get("/api/tags").json()["models"]
        version = c.get("/api/version").json()["version"]
    assert [m["name"] for m in models] == ["lihme", "fake"]
    assert all(m["model"] == m["name"] and m["size"] == 0 and m["details"] == {} for m in models)
    assert version == "0.1.0"


def test_resend_history_no_duplicates_ollama(settings):
    rt = FakeRuntime(chat_replies=["Hello", "Fine"])
    h = {"User-Agent": "ollama-client"}
    first = [{"role": "user", "content": "hi there"}]
    second = [*first, {"role": "assistant", "content": "Hello"},
              {"role": "user", "content": "how are you"}]
    with client_for(settings, rt) as c:
        c.post("/api/chat", json={"messages": first, "stream": False}, headers=h)
        c.post("/api/chat", json={"messages": second, "stream": False}, headers=h)
    conn = connect(settings.db_path)
    rows = conn.execute(
        "SELECT t.role, t.content FROM turns t JOIN sessions s ON s.id = t.session_id "
        "WHERE s.client = 'ollama-client' ORDER BY t.id").fetchall()
    conn.close()
    assert [(r["role"], r["content"]) for r in rows] == [
        ("user", "hi there"), ("assistant", "Hello"),
        ("user", "how are you"), ("assistant", "Fine")]


def test_session_header_works(settings):
    with client_for(settings, FakeRuntime()) as c:
        c.post("/api/chat", json={**CHAT, "stream": False},
               headers={"User-Agent": "a", "X-LIHME-Session": "shared"})
    conn = connect(settings.db_path)
    keys = [r["key"] for r in conn.execute("SELECT key FROM sessions")]
    conn.close()
    assert keys == ["shared"]


@pytest.mark.parametrize("path,body", [
    ("/api/chat", {"messages": []}),
    ("/api/chat", {}),
    ("/api/chat", {"messages": [{"role": "wizard", "content": "hi"}]}),
    ("/api/chat", {**CHAT, "options": {"num_predict": 0}}),
    ("/api/chat", {**CHAT, "options": {"temperature": 3}}),
    ("/api/chat", {**CHAT, "options": "nope"}),
    ("/api/generate", {"prompt": ""}),
    ("/api/generate", {}),
])
def test_400_error_is_plain_string(settings, path, body):
    with client_for(settings, FakeRuntime()) as c:
        r = c.post(path, json=body)
    assert r.status_code == 400
    assert set(r.json()) == {"error"} and isinstance(r.json()["error"], str) and r.json()["error"]


def test_options_map_to_runtime(settings):
    rt = FakeRuntime()
    with client_for(settings, rt) as c:
        c.post("/api/chat", json={**CHAT, "stream": False,
                                  "options": {"num_predict": 7, "temperature": 0.2}})
    _, max_tokens, temperature = next(a for name, a in rt.calls if name == "stream_chat")
    assert (max_tokens, temperature) == (7, 0.2)


@pytest.mark.parametrize("n", [-1, -2])
def test_num_predict_unlimited_maps_to_default(settings, n):
    rt = FakeRuntime()
    with client_for(settings, rt) as c:
        r = c.post("/api/chat", json={**CHAT, "stream": False, "options": {"num_predict": n}})
    assert r.status_code == 200
    _, max_tokens, _ = next(a for name, a in rt.calls if name == "stream_chat")
    assert max_tokens == settings.max_reply_tokens


@pytest.mark.parametrize("n", [0, -3])
def test_num_predict_zero_and_other_negatives_rejected(settings, n):
    with client_for(settings, FakeRuntime()) as c:
        r = c.post("/api/chat", json={**CHAT, "options": {"num_predict": n}})
    assert r.status_code == 400


def test_overflowing_num_predict_is_400(settings):
    with client_for(settings, FakeRuntime()) as c:
        r = c.post("/api/chat", content='{"messages":[{"role":"user","content":"hi"}],'
                                        '"options":{"num_predict":1e400}}')
    assert r.status_code == 400 and isinstance(r.json()["error"], str)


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
        r = c.post("/api/chat", json={**CHAT, "stream": stream})
    assert r.status_code == 502 and "model exploded" in r.json()["error"]


def test_failure_mid_stream_final_error_line(settings):
    with client_for(settings, Failing(after_first=True)) as c:
        with c.stream("POST", "/api/chat", json=CHAT) as r:
            objs = lines(r)
    assert "model exploded" in objs[-1]["error"] and "done" not in objs[-1]


def scope(spec):
    return {"type": "http", "asgi": {"version": "3.0", "spec_version": spec},
            "http_version": "1.1", "method": "POST", "path": "/api/chat",
            "raw_path": b"/api/chat", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 2),
            "scheme": "http", "root_path": "", "state": {}}


@pytest.mark.parametrize("mid_stream", [False, True])
@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_ndjson_disconnect_releases_gate_without_gc(settings, mid_stream, spec):
    rt = FakeRuntime(chat_replies=["a b c d e f g h"] * 2, token_delay=0.02)
    app = create_app(settings, rt)
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
    queue = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        if queue:
            return queue.pop(0)
        if not mid_stream:
            return {"type": "http.disconnect"}
        await asyncio.sleep(3600)

    async def send(message):
        if message["type"] == "http.response.body":
            sent.append(message)
            if not mid_stream or len(sent) >= 2:
                raise OSError("client gone")

    async def drive():
        try:
            await app(scope(spec), receive, send)
        except BaseException:
            pass

    gc.disable()
    try:
        asyncio.run(drive())
        assert app.state.lihme.gate._held is False
        with app.state.lihme.gate.foreground():
            pass
    finally:
        gc.enable()
