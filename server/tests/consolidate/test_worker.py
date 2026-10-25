import json
import threading
import time

import pytest

from lihme.consolidate import worker
from lihme.consolidate.worker import MAX_USER_TURNS_PER_BATCH, run_consolidation
from lihme.runtime.base import Cancelled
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
