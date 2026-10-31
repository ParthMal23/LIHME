"""Turn repository: conversation log with vector + FTS, redaction and session delete."""

import sqlite3

import sqlite_vec

from lihme.store.db import now_iso, transaction
from lihme.store.models import DocEmbedder, Turn

REDACTED_TEXT = "[removed]"


def _row(r: sqlite3.Row) -> Turn:
    return Turn(r["id"], r["session_id"], r["role"], r["content"], r["created_at"],
                bool(r["redacted"]), r["source"])


def append_turn(conn, embed: DocEmbedder, session_id: int, role: str, content: str,
                source: str = "chat", created_at: str | None = None, vec=None) -> int:
    """`vec` lets callers pass a precomputed embedding (embedded outside any transaction)."""
    if vec is None:
        vec = embed([content])[0]  # embed before BEGIN: a failing embedder writes nothing
    with transaction(conn):
        cur = conn.execute(
            "INSERT INTO turns(session_id, role, content, created_at, source) VALUES (?,?,?,?,?)",
            (session_id, role, content, created_at or now_iso(), source),
        )
        turn_id = cur.lastrowid
        conn.execute("INSERT INTO turn_vec(turn_id, embedding) VALUES (?, ?)",
                     (turn_id, sqlite_vec.serialize_float32(vec)))
    return turn_id


def get_turn(conn, turn_id: int) -> Turn:
    r = conn.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)).fetchone()
    if r is None:
        raise KeyError(f"turn {turn_id} not found")
    return _row(r)


def turns_after(conn, session_id: int, after_turn_id: int) -> list[Turn]:
    rows = conn.execute(
        "SELECT * FROM turns WHERE session_id = ? AND id > ? ORDER BY id",
        (session_id, after_turn_id),
    ).fetchall()
    return [_row(r) for r in rows]


def last_turn_before(conn, session_id: int, before_turn_id: int, role: str) -> Turn | None:
    r = conn.execute(
        "SELECT * FROM turns WHERE session_id = ? AND id < ? AND role = ? ORDER BY id DESC LIMIT 1",
        (session_id, before_turn_id, role),
    ).fetchone()
    return _row(r) if r else None


def redact_in_tx(conn, turn_id: int) -> None:
    """Redact without opening a transaction (caller owns it)."""
    conn.execute("UPDATE turns SET content = ?, redacted = 1 WHERE id = ?", (REDACTED_TEXT, turn_id))
    conn.execute("DELETE FROM turn_vec WHERE turn_id = ?", (turn_id,))


def redact_turn(conn, turn_id: int) -> None:
    with transaction(conn):
        redact_in_tx(conn, turn_id)


def delete_session(conn, session_id: int) -> None:
    with transaction(conn):
        ids = [r[0] for r in conn.execute("SELECT id FROM turns WHERE session_id = ?", (session_id,))]
        for tid in ids:
            redact_in_tx(conn, tid)  # scrubs FTS via update trigger before the row goes
            conn.execute("DELETE FROM fact_sources WHERE turn_id = ?", (tid,))
        conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM consolidation_candidates WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
