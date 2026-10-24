import json
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path

import pytest

from lihme.runtime.fake import FakeRuntime
from lihme.seed import load_seed_direct
from lihme.store.db import connect, migrate
from lihme.store.facts import history, list_facts

SEED = Path(__file__).resolve().parents[2] / "seed" / "aarav"


@pytest.fixture
def seeded(tmp_path):
    conn = connect(tmp_path / "seed.db")
    migrate(conn, None)
    res = load_seed_direct(conn, partial(FakeRuntime().embed, kind="document"), SEED)
    return conn, res


def _key():
    return json.loads((SEED / "answer_key.json").read_text(encoding="utf-8"))


def test_seed_counts(seeded):
    conn, res = seeded
    assert res.facts == len(_key()) >= 30
    assert res.sessions == 6
    assert conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == res.facts
    assert conn.execute("SELECT COUNT(*) FROM turns WHERE source='seed'").fetchone()[0] == res.turns


def test_every_fact_has_source(seeded):
    conn, _ = seeded
    sessions = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                for p in (SEED / "sessions").glob("*.json")}
    for f in _key():
        turns = sessions[f["source"]["session"]]["turns"]
        i = f["source"]["turn_index"]
        assert 0 <= i < len(turns), f
        assert turns[i]["role"] == "user", f
        assert f["evidence"].lower() in turns[i]["content"].lower(), f
    # every stored fact is linked to a source turn
    for row in conn.execute("SELECT id FROM facts"):
        assert conn.execute("SELECT 1 FROM fact_sources WHERE fact_id=?", (row[0],)).fetchone()


def test_changed_facts_are_retired_with_history(seeded):
    conn, _ = seeded
    pune = next(f for f in list_facts(conn) if f.entity == "user" and f.attribute == "city")
    assert pune.value == "Pune"
    chain = history(conn, pune.id)
    assert [f.value for f in chain] == ["Pune", "Indore"]
    assert chain[1].status == "retired" and chain[1].valid_to
    vals = {(f.attribute, f.value) for f in list_facts(conn)}
    assert ("cgpa", "8.4") in vals and ("cgpa", "8.1") not in vals
    assert ("hometown", "Indore") in vals


def test_questions_count_is_25():
    qs = json.loads((SEED / "questions.json").read_text(encoding="utf-8"))
    assert len(qs) == 25
    assert all(q["question"] and q["expected_any"] for q in qs)


def test_timestamps_are_utc_two_minutes_apart(seeded):
    conn, _ = seeded
    for p in (SEED / "sessions").glob("*.json"):
        s = json.loads(p.read_text(encoding="utf-8"))
        start = datetime.fromisoformat(s["started_at"]).astimezone(timezone.utc)
        rows = conn.execute(
            "SELECT t.created_at FROM turns t JOIN sessions x ON x.id=t.session_id "
            "WHERE x.key=? ORDER BY t.id", (f"seed-{s['session']}",)).fetchall()
        assert [datetime.fromisoformat(r[0]) for r in rows] == [
            start + timedelta(minutes=2 * i) for i in range(len(s["turns"]))]
