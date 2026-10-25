from functools import partial

import pytest

from lihme.runtime.base import ChatMessage as M
from lihme.runtime.fake import FakeRuntime
from lihme.sessions import log_new_messages, log_reply, resolve_session
from lihme.store.db import connect, migrate
from lihme.store.profile import save_profile_version
from lihme.store.turns import redact_turn, turns_after


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    migrate(c, None)
    return c


@pytest.fixture
def embed():
    return partial(FakeRuntime().embed, kind="document")


def _req(conn, embed, msgs, header=None):
    s = resolve_session(conn, client="c", messages=msgs, header_session=header)
    log_new_messages(conn, embed, s, msgs)
    return s


def _count(conn):
    return conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]


def test_resend_full_history_logs_only_new(conn, embed):
    u1, a1, u2, a2, u3 = M("user", "q1"), M("assistant", "a1"), M("user", "q2"), M("assistant", "a2"), M("user", "q3")
    s1 = _req(conn, embed, [M("system", "sys"), u1])
    s2 = _req(conn, embed, [M("system", "sys"), u1, a1, u2])
    s3 = _req(conn, embed, [u1, a1, u2, a2, u3])
    assert s1.id == s2.id == s3.id
    assert _count(conn) == 5


def test_edited_history_starts_new_session(conn, embed):
    a = _req(conn, embed, [M("user", "q1"), M("assistant", "a1"), M("user", "q2")])
    b = _req(conn, embed, [M("user", "q1")])
    assert b.id != a.id
    assert conn.execute("SELECT key FROM sessions WHERE id=?", (b.id,)).fetchone()[0].endswith("#2")


def test_edited_content_forks(conn, embed):
    a = _req(conn, embed, [M("user", "q1"), M("assistant", "a1"), M("user", "q2")])
    b = _req(conn, embed, [M("user", "q1"), M("assistant", "a1 EDITED"), M("user", "q2")])
    assert b.id != a.id and b.logged_count == 0
    assert _count(conn) == 6


def test_fork_is_reused_on_next_request(conn, embed):
    _req(conn, embed, [M("user", "q1"), M("assistant", "a1"), M("user", "q2")])
    h = [M("user", "q1"), M("assistant", "x"), M("user", "q2")]
    b = _req(conn, embed, h)
    c = _req(conn, embed, h + [M("assistant", "y"), M("user", "q3")])
    assert c.id == b.id
    assert _count(conn) == 3 + 3 + 2


def test_redacted_turn_does_not_fork(conn, embed):
    h = [M("user", "secret"), M("assistant", "a1"), M("user", "q2")]
    a = _req(conn, embed, h)
    redact_turn(conn, turns_after(conn, a.id, 0)[0].id)
    b = _req(conn, embed, h + [M("assistant", "a2"), M("user", "q3")])
    assert b.id == a.id


def test_reply_counts_as_logged(conn, embed):
    s = _req(conn, embed, [M("user", "u1")])
    log_reply(conn, embed, s, "r1")
    s2 = _req(conn, embed, [M("user", "u1"), M("assistant", "r1 "), M("user", "u2")])
    assert s2.id == s.id
    assert [t.content for t in turns_after(conn, s.id, 0)] == ["u1", "r1", "u2"]


def test_profile_frozen_per_session(conn, embed):
    p1 = save_profile_version(conn, "p1", 1, [])
    s = _req(conn, embed, [M("user", "hi")])
    save_profile_version(conn, "p2", 1, [])
    s2 = resolve_session(conn, client="c", messages=[M("user", "hi")], header_session=None)
    assert s.profile_version_id == s2.profile_version_id == p1


def test_no_profile_is_none(conn):
    s = resolve_session(conn, client="c", messages=[M("user", "hi")], header_session=None)
    assert s.profile_version_id is None


def test_header_session_wins(conn, embed):
    a = _req(conn, embed, [M("user", "one")], header="h")
    b = _req(conn, embed, [M("user", "one"), M("assistant", "r"), M("user", "two")], header="h")
    assert a.id == b.id
    assert conn.execute("SELECT key FROM sessions").fetchone()[0] == "h"


def test_no_user_message_raises(conn):
    with pytest.raises(ValueError):
        resolve_session(conn, client="c", messages=[M("system", "s")], header_session=None)


def test_resolve_key_collision_returns_existing(conn, embed, monkeypatch):
    import lihme.sessions as ss
    msgs = [M("user", "race")]
    existing = resolve_session(conn, client="c", messages=msgs, header_session=None)
    real = ss._lookup
    calls = []

    def stale(c, base):
        calls.append(1)
        return {} if len(calls) == 1 else real(c, base)

    monkeypatch.setattr(ss, "_lookup", stale)
    got = resolve_session(conn, client="c", messages=msgs, header_session=None)
    assert got.id == existing.id and len(calls) == 2


def test_stale_session_does_not_duplicate_log(conn, embed):
    msgs = [M("user", "a"), M("assistant", "b"), M("user", "c")]
    s = resolve_session(conn, client="c", messages=msgs, header_session=None)
    log_new_messages(conn, embed, s, msgs)
    assert log_new_messages(conn, embed, s, msgs) == []
    assert _count(conn) == 3
    assert conn.execute("SELECT logged_count FROM sessions").fetchone()[0] == 3
