import json
from functools import partial

import pytest

from lihme.consolidate.worker import run_consolidation
from lihme.replay import log_sessions
from lihme.runtime.gate import RuntimeGate
from lihme.seed import default_seed_dir
from lihme.store.db import connect, migrate
from lihme.store.facts import add_fact, get_fact, list_facts, supersede_fact
from lihme.store.models import FactInput

pytestmark = pytest.mark.slow


def _active(conn, entity, attribute=None):
    return [f for f in list_facts(conn) if f.entity == entity and attribute in (None, f.attribute)]


def _chain(by_id, fact):
    """Ids of the facts `fact` superseded, newest first."""
    out, cur = [], fact
    while cur["supersedes_id"] in by_id and cur["supersedes_id"] not in out:
        out.append(cur["supersedes_id"])
        cur = by_id[cur["supersedes_id"]]
    return out


def test_moved_city_retires_old(replay_db):
    """Any attribute: an active Pune fact must supersede (via a retired chain) an Indore fact."""
    rows = replay_db.execute("SELECT id, value, status, supersedes_id FROM facts WHERE entity='user'").fetchall()
    by_id = {r["id"]: r for r in rows}
    pune = [r for r in rows if r["status"] == "active" and "pune" in r["value"].lower()]
    assert any(
        any("indore" in by_id[i]["value"].lower() for i in chain)
        and all(by_id[i]["status"] == "retired" for i in chain)
        for chain in (_chain(by_id, r) for r in pune))


def test_fact_in_question_kept(replay_db):
    assert any("peanut" in f.value.lower() for f in _active(replay_db, "user"))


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
    # whatever label the model chose for the session-01 CGPA, the user edits that fact
    cur = [f for f in _active(conn, "user") if f.value == "8.1"]
    attribute = cur[0].attribute if cur else "cgpa"
    fi = FactInput("user", attribute, "8.2", "number", "The user's CGPA is 8.2.", 0.6,
                   cur[0].topic_id if cur else None, None)
    mine = supersede_fact(conn, embed, cur[0].id, fi, [], "user") if cur else add_fact(conn, embed, fi, [], "user")
    log_sessions(settings.db_path, embed, seed, only=("06",))
    run_consolidation(settings.db_path, runtime, RuntimeGate(), settings)
    fact = get_fact(conn, mine)
    assert (fact.status, fact.value) == ("active", "8.2")
    assert not [f for f in _active(conn, "user") if f.value == "8.4"]
    sug = conn.execute("SELECT fact_id, candidate_json FROM suggestions").fetchall()
    assert [r["fact_id"] for r in sug if json.loads(r["candidate_json"])["value"] == "8.4"] == [mine]
    conn.close()
