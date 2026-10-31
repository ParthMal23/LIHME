import json
import sqlite3
import threading
import time
from dataclasses import replace

import pytest

from lihme.consolidate import worker
from lihme.consolidate.worker import MAX_USER_TURNS_PER_BATCH, run_consolidation
from lihme.runtime.base import Cancelled, RuntimeFailure
from lihme.runtime.fake import FakeRuntime
from lihme.runtime.gate import RuntimeGate
from lihme.store.db import connect, migrate
from lihme.store.profile import latest_profile
from lihme.store.turns import append_turn


def _fact(attr, value, idx=1):
    return {"entity": "user", "attribute": attr, "value": value,
            "statement": f"The user likes {value}.", "topic_path": ["Life"],
            "importance": 0.5, "source_turn_index": idx}


def _extract(*facts):
    return {"facts": list(facts)}


@pytest.fixture
def db(settings):
    c = connect(settings.db_path)
    migrate(c, None)
    c.execute("INSERT INTO sessions(key, client) VALUES ('s1', 'test')")
    return c


def _turns(conn, n, text="I really enjoy playing chess, go and shogi on weekends"):
    emb = lambda t: FakeRuntime().embed(t, "document")  # noqa: E731
    return [append_turn(conn, emb, 1, "user", f"{text} {i}") for i in range(n)]


def _calls(rt):
    return sum(1 for k, _ in rt.calls if k == "complete_json")


def test_one_extract_call_per_user_turn(db, settings):
    _turns(db, 9)
    rt = FakeRuntime()
    run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    assert MAX_USER_TURNS_PER_BATCH == 1 and _calls(rt) == 9
    assert db.execute("SELECT consolidated_through_turn_id FROM sessions").fetchone()[0] == 9
    again = FakeRuntime()
    run_consolidation(settings.db_path, again, RuntimeGate(), settings)
    assert _calls(again) == 0


def test_malformed_json_skipped_run_continues(db, settings):
    _turns(db, 1)
    rt = FakeRuntime(json_replies=[_extract(_fact("hobby", "chess"), _fact("hobby", "go")),
                                   "not json"])
    s = run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    assert (s.skipped, s.added, s.cancelled) == (1, 1, False)
    st = [r[0] for r in db.execute("SELECT status FROM consolidation_candidates ORDER BY id")]
    assert st == ["done", "skipped"]
    assert db.execute("SELECT COUNT(*) FROM activity_log WHERE kind='consolidate.skip'").fetchone()[0] == 1


class _CancelOnDecide(FakeRuntime):
    def __init__(self, gate, *a, **k):
        super().__init__(*a, **k)
        self.gate = gate

    def complete_json(self, messages, schema, *, max_tokens, cancel=None):
        out = super().complete_json(messages, schema, max_tokens=max_tokens, cancel=cancel)
        if _calls(self) == 2:  # first decide done: ask the worker to stop
            cancel.set()
        return out


def test_cancel_then_resume(db, settings):
    _turns(db, 1)
    gate = RuntimeGate()
    rt = _CancelOnDecide(gate, json_replies=[_extract(_fact("hobby", "chess"), _fact("hobby", "go"),
                                                     _fact("hobby", "shogi")), {"action": "ADD", "fact_id": None}])
    s1 = run_consolidation(settings.db_path, rt, gate, settings)
    assert s1.cancelled and s1.added == 2
    assert db.execute("SELECT consolidated_through_turn_id FROM sessions").fetchone()[0] is None
    rt2 = FakeRuntime()
    s2 = run_consolidation(settings.db_path, rt2, gate, settings)
    assert not s2.cancelled and s2.added == 1 and _calls(rt2) == 1  # decide only, no re-extract
    assert db.execute("SELECT consolidated_through_turn_id FROM sessions").fetchone()[0] == 1


def test_backup_before_run(db, settings):
    _turns(db, 1)
    run_consolidation(settings.db_path, FakeRuntime(), RuntimeGate(), settings)
    assert len(list((settings.data_dir / "backups").glob("lihme-*.db"))) == 1


def test_no_work_no_backup(db, settings):
    s = run_consolidation(settings.db_path, FakeRuntime(), RuntimeGate(), settings)
    assert s.sessions == 0 and not (settings.data_dir / "backups").exists()
    assert worker.has_work(settings.db_path) is False


def test_profile_rebuilt_after_change(db, settings):
    _turns(db, 1)
    rt = FakeRuntime(json_replies=[_extract(_fact("hobby", "chess"))])
    run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    assert "chess" in latest_profile(db).text


class _Slow(FakeRuntime):
    entered = threading.Event()

    def complete_json(self, messages, schema, *, max_tokens, cancel=None):
        self.entered.set()
        if not cancel.wait(5):
            raise AssertionError("never cancelled")
        raise Cancelled()


def test_chat_preempts_consolidation(db, settings):
    _turns(db, 1)
    gate, out, rt = RuntimeGate(), [], _Slow()
    t = threading.Thread(target=lambda: out.append(run_consolidation(settings.db_path, rt, gate, settings)))
    t.start()
    assert rt.entered.wait(5)
    with gate.foreground():
        time.sleep(0.005)
    t.join(5)
    assert out and out[0].cancelled


def test_trailing_assistant_turn_advances_without_extract(db, settings):
    emb = lambda t: FakeRuntime().embed(t, "document")  # noqa: E731
    append_turn(db, emb, 1, "user", "I really enjoy playing chess on weekends")
    last = append_turn(db, emb, 1, "assistant", "Nice, chess is fun")
    rt = FakeRuntime(json_replies=[_extract(_fact("hobby", "chess"))])
    run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    assert db.execute("SELECT consolidated_through_turn_id FROM sessions").fetchone()[0] == last
    # an assistant-only tail after the pointer: no extract call, pointer still advances
    tail = append_turn(db, emb, 1, "assistant", "Anything else?")
    rt2 = FakeRuntime()
    run_consolidation(settings.db_path, rt2, RuntimeGate(), settings)
    assert _calls(rt2) == 0
    assert db.execute("SELECT consolidated_through_turn_id FROM sessions").fetchone()[0] == tail


def test_known_labels_from_active_facts(db, settings):
    _turns(db, 2)
    rt = FakeRuntime(json_replies=[_extract(_fact("hobby", "chess"), _fact("pastime", "shogi"))])
    run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    second = [c for k, c in rt.calls if k == "complete_json"][-1][0][1].content
    assert "Labels already used: entities: user; attributes: hobby, pastime" in second
    assert worker.known_labels(db).attributes == ("hobby", "pastime")


def test_dropped_candidate_logged(db, settings):
    _turns(db, 1)
    rt = FakeRuntime(json_replies=[_extract(_fact("hobby", "unknown"), _fact("hobby", "zorblax"))])
    run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    rows = [json.loads(r[0]) for r in db.execute("SELECT detail_json FROM activity_log WHERE kind='extract.drop'")]
    assert [r["reason"] for r in rows] == ["placeholder value", "value not grounded in source turn"]


class _RaiseOnCall(FakeRuntime):
    """complete_json raises `exc` on the listed call numbers (1-based), else behaves as FakeRuntime."""

    def __init__(self, exc, on_calls, *a, **k):
        super().__init__(*a, **k)
        self.exc, self.on_calls = exc, on_calls

    def complete_json(self, messages, schema, *, max_tokens, cancel=None):
        out = super().complete_json(messages, schema, max_tokens=max_tokens, cancel=cancel)
        if _calls(self) in self.on_calls:
            raise self.exc
        return out


def _pointer(db, sid):
    return db.execute("SELECT consolidated_through_turn_id FROM sessions WHERE id=?", (sid,)).fetchone()[0]


def test_extract_value_error_skipped_next_session_runs(db, settings):
    _turns(db, 1)
    db.execute("INSERT INTO sessions(key, client) VALUES ('s2', 'test')")
    emb = lambda t: FakeRuntime().embed(t, "document")  # noqa: E731
    t2 = append_turn(db, emb, 2, "user", "I really enjoy playing chess on weekends")
    rt = _RaiseOnCall(ValueError("Requested tokens exceed context window"), {1},
                      json_replies=[{}, _extract(_fact("hobby", "chess"))])
    s = run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    assert (s.sessions, s.skipped, s.added, s.cancelled) == (2, 1, 1, False)
    assert _pointer(db, 1) == 1 and _pointer(db, 2) == t2
    log = [json.loads(r[0]) for r in db.execute("SELECT detail_json FROM activity_log WHERE kind='consolidate.skip'")]
    assert log[0]["error"].startswith("ValueError: Requested tokens")


def test_candidate_runtime_error_skipped(db, settings):
    _turns(db, 1)
    rt = _RaiseOnCall(RuntimeError("backend died"), {2},
                      json_replies=[_extract(_fact("hobby", "chess"), _fact("hobby", "go"))])
    s = run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    assert (s.skipped, s.added) == (1, 1) and _pointer(db, 1) == 1
    st = db.execute("SELECT status, detail FROM consolidation_candidates ORDER BY id").fetchall()
    assert st[0][0] == "done" and tuple(st[1]) == ("skipped", "RuntimeError: backend died")


def test_cancel_during_extract_still_propagates(db, settings):
    _turns(db, 1)
    s = run_consolidation(settings.db_path, _RaiseOnCall(Cancelled(), {1}), RuntimeGate(), settings)
    assert s.cancelled and _pointer(db, 1) is None


def test_session_level_error_does_not_stop_run(db, settings, monkeypatch):
    _turns(db, 1)
    db.execute("INSERT INTO sessions(key, client) VALUES ('s2', 'test')")
    emb = lambda t: FakeRuntime().embed(t, "document")  # noqa: E731
    t2 = append_turn(db, emb, 2, "user", "I really enjoy playing chess on weekends")
    real = worker._run_session

    def boom(conn, runtime, cancel, counts, sid, *a):
        if sid == 1:
            raise RuntimeError("disk on fire")
        return real(conn, runtime, cancel, counts, sid, *a)

    monkeypatch.setattr(worker, "_run_session", boom)
    s = run_consolidation(settings.db_path, FakeRuntime(), RuntimeGate(), settings)
    assert not s.cancelled and _pointer(db, 2) == t2
    rows = db.execute("SELECT detail_json FROM activity_log WHERE kind='consolidate.session_error'").fetchall()
    assert json.loads(rows[0][0]) == {"session_id": 1, "error": "RuntimeError: disk on fire"}


def test_long_turn_chunked_by_setting(db, settings):
    emb = lambda t: FakeRuntime().embed(t, "document")  # noqa: E731
    append_turn(db, emb, 1, "user", "\n\n".join(f"paragraph {i} " + "word " * 8 for i in range(3)))
    rt = FakeRuntime()
    run_consolidation(settings.db_path, rt, RuntimeGate(), replace(settings, extract_max_turn_tokens=12))
    assert _calls(rt) == 3


@pytest.mark.parametrize("exc", [RuntimeFailure("ollama down"), sqlite3.OperationalError("database is locked"),
                                 ConnectionError("refused")])
def test_transient_extract_error_ends_run_without_advancing(db, settings, exc):
    _turns(db, 2)
    s = run_consolidation(settings.db_path, _RaiseOnCall(exc, {1}), RuntimeGate(), settings)
    assert s.error == f"{type(exc).__name__}: {exc}" and s.skipped == 0 and not s.cancelled
    assert _pointer(db, 1) is None
    assert db.execute("SELECT COUNT(*) FROM consolidation_candidates").fetchone()[0] == 0
    kinds = [r[0] for r in db.execute("SELECT kind FROM activity_log")]
    assert "consolidate.transient" in kinds
    retry = run_consolidation(settings.db_path, FakeRuntime(), RuntimeGate(), settings)
    assert retry.error is None and _pointer(db, 1) == 2


def test_transient_candidate_error_leaves_it_pending(db, settings):
    _turns(db, 1)
    rt = _RaiseOnCall(RuntimeFailure("ollama down"), {2},
                      json_replies=[_extract(_fact("hobby", "chess"), _fact("hobby", "go"))])
    s = run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    assert s.error and s.added == 1 and _pointer(db, 1) is None
    st = [r[0] for r in db.execute("SELECT status FROM consolidation_candidates ORDER BY id")]
    assert st == ["done", "pending"]
    retry = run_consolidation(settings.db_path, FakeRuntime(), RuntimeGate(), settings)
    assert retry.error is None and _pointer(db, 1) == 1


def test_run_passes_context_size_to_extraction(db, settings, monkeypatch):
    _turns(db, 1)
    seen = {}

    def fake_extract(*a, **kw):
        seen.update(kw)
        return []

    monkeypatch.setattr(worker, "extract_candidates", fake_extract)
    run_consolidation(settings.db_path, FakeRuntime(), RuntimeGate(), replace(settings, n_ctx=2048))
    assert seen["n_ctx"] == 2048 and seen["max_turn_tokens"] == settings.extract_max_turn_tokens


def test_operational_error_classification():
    from lihme.consolidate.worker import _transient

    assert _transient(sqlite3.OperationalError("database is locked"))
    assert _transient(sqlite3.OperationalError("database table is busy"))
    assert not _transient(sqlite3.OperationalError("Dimension mismatch for inserted vector"))
    assert not _transient(ValueError("bad"))


def _say(conn, role, text):
    return append_turn(conn, lambda t: FakeRuntime().embed(t, "document"), 1, role, text)


def _prompts(rt):
    return [args[0][1].content for kind, args in rt.calls if kind == "complete_json"]


def test_extraction_gets_previous_turns_as_read_only_context(db, settings):
    _say(db, "user", "My sister Diya just got back from Oslo.")
    _say(db, "assistant", "Lovely. What does she do?")
    _say(db, "user", "She's a doctor.")
    rt = FakeRuntime(json_replies=[_extract(), _extract()])
    run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    second = _prompts(rt)[1]
    assert ("Context (do not extract from it):\nuser: My sister Diya just got back from Oslo.\n"
            "assistant: Lovely. What does she do?\n[1] She's a doctor.") in second
    assert "Context" not in _prompts(rt)[0]


def test_decide_sees_turn_text_and_other_label(db, settings):
    _say(db, "user", "I live in Indore these days.")
    _say(db, "user", "We moved to Pune last week.")
    rt = FakeRuntime(json_replies=[_extract(_fact("city", "Indore")), _extract(_fact("home_city", "Pune")),
                                   {"action": "UPDATE", "fact_id": 1}])
    s = run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    assert 'User said: "We moved to Pune last week."' in _prompts(rt)[2]
    assert (s.added, s.updated) == (1, 1)
    assert [r[0] for r in db.execute("SELECT attribute FROM facts WHERE status='active'")] == ["home_city"]


def test_relation_only_fact_attaches_to_the_known_person(db, settings):
    _say(db, "user", "My friend Kabir is great.")
    _say(db, "user", "My friend turned 25 today.")
    kabir = {**_fact("name", "Kabir"), "entity": "friend"}
    age = {**_fact("age", "25"), "entity": "friend"}
    rt = FakeRuntime(json_replies=[_extract(kabir), _extract(age)])
    run_consolidation(settings.db_path, rt, RuntimeGate(), settings)
    rows = db.execute("SELECT entity, attribute FROM facts WHERE status='active' ORDER BY id").fetchall()
    assert [tuple(r) for r in rows] == [("friend:kabir", "name"), ("friend:kabir", "age")]
