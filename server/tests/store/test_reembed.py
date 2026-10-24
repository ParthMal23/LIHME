from functools import partial

import pytest
import sqlite_vec

from lihme.runtime.fake import FakeRuntime
from lihme.store.facts import add_fact, delete_fact
from lihme.store.models import FactInput
from lihme.store.reembed import reembed_all
from lihme.store.turns import append_turn, redact_turn


def _fi(v):
    return FactInput("user", "city", v, "text", f"User lives in {v}", 0.5)


def _meta(conn):
    return {r[0]: (r[1], r[2]) for r in conn.execute(
        "SELECT table_name, model_id, created_at FROM embeddings_meta")}


def test_reembed_swaps_tables(conn, embed):
    a = add_fact(conn, embed, _fi("Pune"), [], "user")
    gone = add_fact(conn, embed, _fi("Goa"), [], "user")
    delete_fact(conn, gone, redact_sources=False)
    t1 = append_turn(conn, embed, 1, "user", "hello there")
    t2 = append_turn(conn, embed, 1, "user", "secret")
    redact_turn(conn, t2)
    reembed_all(conn, embed, "fake-v2")
    m = _meta(conn)
    assert m["fact_vec"][0] == m["turn_vec"][0] == "fake-v2"
    assert [r[0] for r in conn.execute("SELECT fact_id FROM fact_vec")] == [a]
    assert [r[0] for r in conn.execute("SELECT turn_id FROM turn_vec")] == [t1]
    q = sqlite_vec.serialize_float32(embed(["User lives in Pune"])[0])
    hit = conn.execute("SELECT fact_id FROM fact_vec WHERE embedding MATCH ? AND k=1", (q,)).fetchone()
    assert hit[0] == a
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert not {n for n in names if n.endswith("_new") or n.endswith("_old")}
    # inserts still work on the swapped table
    add_fact(conn, embed, _fi("Delhi"), [], "user")


def test_reembed_failure_leaves_originals(conn, embed, monkeypatch):
    for i in range(70):
        add_fact(conn, embed, _fi(f"City{i}"), [], "user")
    before_meta = _meta(conn)
    before_ids = [r[0] for r in conn.execute("SELECT fact_id FROM fact_vec ORDER BY fact_id")]
    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return embed(texts)

    with pytest.raises(RuntimeError):
        reembed_all(conn, flaky, "fake-v2")
    assert _meta(conn) == before_meta
    assert [r[0] for r in conn.execute("SELECT fact_id FROM fact_vec ORDER BY fact_id")] == before_ids
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert "fact_vec_new" not in names and "fact_vec_old" not in names
