import threading

import pytest

from lihme.chat_service import AppState, ChatRequest, handle_chat
from lihme.runtime.base import ChatMessage as M
from lihme.runtime.base import RuntimeFailure
from lihme.runtime.fake import FakeRuntime
from lihme.runtime.gate import RuntimeGate
from lihme.store.db import connect, migrate
from lihme.store.profile import save_profile_version


def state_for(settings, runtime, activity=None):
    conn = connect(settings.db_path)
    migrate(conn, None)
    conn.close()
    return AppState(settings, runtime, RuntimeGate(), settings.db_path, activity or (lambda: None))


def req(*messages, client="t"):
    return ChatRequest(client, list(messages), True, None, 0.7, None)


def turns(settings):
    conn = connect(settings.db_path)
    try:
        return [(r["role"], r["content"]) for r in conn.execute("SELECT role, content FROM turns ORDER BY id")]
    finally:
        conn.close()


def test_closing_stream_releases_gate_and_logs_partial(settings):
    rt = FakeRuntime(chat_replies=["alpha beta gamma delta", "second reply"])
    st = state_for(settings, rt)
    gen = handle_chat(st, req(M("user", "hello there")))
    assert next(gen) == "alpha"
    gen.close()  # client disconnect
    out = []
    t = threading.Thread(target=lambda: out.extend(handle_chat(st, req(M("user", "another one")))))
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "gate was not released after the generator closed"
    assert "".join(out) == "second reply"
    assert ("assistant", "alpha") in turns(settings)


def test_activity_signalled_on_disconnect(settings):
    hits = []
    st = state_for(settings, FakeRuntime(chat_replies=["a b"]), lambda: hits.append(1))
    gen = handle_chat(st, req(M("user", "hello")))
    next(gen)
    gen.close()
    assert hits == [1]


def test_activity_signalled_when_failing_before_the_gate(settings):
    hits = []
    st = state_for(settings, FakeRuntime(), lambda: hits.append(1))
    bad = ChatRequest("t", [M("system", "only system")], True, None, 0.7, None)
    with pytest.raises(ValueError):
        next(handle_chat(st, bad))
    assert hits == [1]


def test_model_failure_raises_on_first_pull(settings):
    class Boom(FakeRuntime):
        def stream_chat(self, *a, **k):
            raise RuntimeFailure("model down")
            yield ""

    st = state_for(settings, Boom())
    with pytest.raises(RuntimeFailure):
        next(handle_chat(st, req(M("user", "hi"))))
    with st.gate.foreground():  # gate is free afterwards
        pass


def test_recall_query_is_previous_turn_plus_last_user(seeded_settings):
    rt = FakeRuntime(chat_replies=["ok"])
    st = state_for(seeded_settings, rt)
    list(handle_chat(st, req(M("user", "I moved"), M("assistant", "Congrats"), M("user", "Where do I live?"))))
    queries = [c[1][0] for c in rt.calls if c[0] == "embed" and c[1][1] == "query"]
    assert queries == [("Congrats\nWhere do I live?",)]


def test_profile_frozen_per_session(settings):
    conn = connect(settings.db_path)
    migrate(conn, None)
    save_profile_version(conn, "PROFILE-ONE", 3, [])
    conn.close()
    rt = FakeRuntime(chat_replies=["a", "b"])
    st = state_for(settings, rt)
    first = M("user", "hello")
    list(handle_chat(st, req(first)))
    conn = connect(settings.db_path)
    save_profile_version(conn, "PROFILE-TWO", 3, [])
    conn.close()
    list(handle_chat(st, req(first, M("assistant", "a"), M("user", "again"))))
    cores = [c[1][0][0].content for c in rt.calls if c[0] == "stream_chat"]
    assert "PROFILE-ONE" in cores[0] and "PROFILE-ONE" in cores[1]
    assert "PROFILE-TWO" not in cores[1]
