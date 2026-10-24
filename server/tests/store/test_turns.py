import pytest

from lihme.store.db import transaction
from lihme.store.facts import add_fact
from lihme.store.models import FactInput
from lihme.store.turns import append_turn, delete_session, get_turn, redact_turn, turns_after


def test_append_and_after(conn, embed):
    a = append_turn(conn, embed, 1, "user", "hello there")
    b = append_turn(conn, embed, 1, "assistant", "hi")
    assert [t.id for t in turns_after(conn, 1, a)] == [b]
    assert conn.execute("SELECT 1 FROM turn_vec WHERE turn_id=?", (a,)).fetchone()


def test_failing_embedder_writes_nothing(conn):
    def boom(_):
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        append_turn(conn, boom, 1, "user", "x")
    assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0


def test_transaction_rolls_back(conn):
    with pytest.raises(ValueError):
        with transaction(conn):
            conn.execute("INSERT INTO sessions(key, client) VALUES ('s2','c')")
            raise ValueError
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1


def test_redact_turn(conn, embed):
    t = append_turn(conn, embed, 1, "user", "secret zebra")
    redact_turn(conn, t)
    assert get_turn(conn, t).content == "[removed]" and get_turn(conn, t).redacted
    assert not conn.execute("SELECT 1 FROM turns_fts WHERE turns_fts MATCH 'zebra'").fetchone()
    assert not conn.execute("SELECT 1 FROM turn_vec WHERE turn_id=?", (t,)).fetchone()


def test_delete_session_removes_turns(conn, embed):
    t = append_turn(conn, embed, 1, "user", "secret zebra")
    f = add_fact(conn, embed, FactInput("user", "city", "Pune", "text", "user city Pune", 0.5), [t], "user")
    delete_session(conn, 1)
    assert conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM turn_vec").fetchone()[0] == 0
    assert not conn.execute("SELECT 1 FROM turns_fts WHERE turns_fts MATCH 'zebra'").fetchone()
    assert conn.execute("SELECT COUNT(*) FROM fact_sources").fetchone()[0] == 0
    assert conn.execute("SELECT status FROM facts WHERE id=?", (f,)).fetchone()[0] == "active"
