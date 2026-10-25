import json
from functools import partial

import pytest

from lihme.consolidate.worker import run_consolidation
from lihme.replay import log_sessions
from lihme.runtime.gate import RuntimeGate
from lihme.seed import default_seed_dir
from lihme.store.db import connect, migrate
from lihme.store.facts import add_fact, list_facts, supersede_fact
from lihme.store.models import FactInput

pytestmark = pytest.mark.slow


def _active(conn, entity, attribute):
    return [f for f in list_facts(conn) if (f.entity, f.attribute) == (entity, attribute)]


def test_moved_city_retires_old(replay_db):
    rows = replay_db.execute(
        "SELECT value, status, supersedes_id, id FROM facts WHERE entity='user' AND attribute='city'").fetchall()
    old = next(r for r in rows if r["value"].lower() == "indore")
    new = next(r for r in rows if r["value"].lower() == "pune")
    assert old["status"] == "retired" and new["status"] == "active"
    # an intermediate city fact may sit between Indore and Pune: follow the supersedes chain back
    by_id = {r["id"]: r for r in rows}
    chain, cur = [], new
    while cur["supersedes_id"] in by_id and cur["supersedes_id"] not in chain:
        chain.append(cur["supersedes_id"])
        cur = by_id[cur["supersedes_id"]]
    assert old["id"] in chain
    assert all(by_id[i]["status"] == "retired" for i in chain)


def test_fact_in_question_kept(replay_db):
    assert any("peanut" in f.value.lower() for f in _active(replay_db, "user", "allergy"))


def test_small_talk_adds_nothing(replay_db):
    n = replay_db.execute(
        "SELECT COUNT(*) FROM fact_sources fs JOIN turns t ON t.id = fs.turn_id "
        "JOIN sessions s ON s.id = t.session_id WHERE s.key = 'seed-05'").fetchone()[0]
    assert n == 0


def test_user_edit_not_overwritten(real_settings, runtime, tmp_path):
    from dataclasses import replace

    settings = replace(real_settings, data_dir=tmp_path, db_path=tmp_path / "edit.db")
    conn = connect(settings.db_path)
    migrate(conn, None)
    embed = partial(runtime.embed, kind="document")
    seed = default_seed_dir()
    log_sessions(settings.db_path, embed, seed, only=("01",))
    run_consolidation(settings.db_path, runtime, RuntimeGate(), settings)
    cur = _active(conn, "user", "cgpa")
    fi = FactInput("user", "cgpa", "8.2", "number", "The user's CGPA is 8.2.", 0.6,
                   cur[0].topic_id if cur else None, None)
    mine = supersede_fact(conn, embed, cur[0].id, fi, [], "user") if cur else add_fact(conn, embed, fi, [], "user")
    log_sessions(settings.db_path, embed, seed, only=("06",))
    run_consolidation(settings.db_path, runtime, RuntimeGate(), settings)
    fact = next(f for f in _active(conn, "user", "cgpa"))
    assert (fact.id, fact.value) == (mine, "8.2")
    sug = conn.execute("SELECT fact_id, candidate_json FROM suggestions").fetchall()
    assert [r["fact_id"] for r in sug if "cgpa" in json.loads(r["candidate_json"])["attribute"]] == [mine]
    conn.close()
