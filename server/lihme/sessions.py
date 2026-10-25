"""Session resolution and turn logging.

Chat clients resend the whole conversation each request; a session is found (or
forked on edited history) and only messages beyond `logged_count` are logged.
"""

import hashlib
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from lihme.runtime.base import ChatMessage
from lihme.store.db import now_iso, transaction
from lihme.store.models import DocEmbedder
from lihme.store.profile import latest_profile
from lihme.store.turns import REDACTED_TEXT, append_turn


@dataclass(frozen=True)
class Session:
    id: int
    client: str
    profile_version_id: int | None
    logged_count: int


def _prior(messages: Sequence[ChatMessage]) -> list[ChatMessage]:
    return [m for m in messages if m.role != "system"]


def _base_key(client: str, prior: Sequence[ChatMessage]) -> str:
    first = next((m for m in prior if m.role == "user"), prior[0])
    return hashlib.sha256((client + "\n" + first.content).encode()).hexdigest()


def _fork_index(key: str, base: str) -> int | None:
    if key == base:
        return 1
    suffix = key[len(base) + 1:] if key.startswith(base + "#") else ""
    return int(suffix) if suffix.isdigit() else None


def _prefix_matches(conn, row, prior: Sequence[ChatMessage]) -> bool:
    n = row["logged_count"]
    if n > len(prior):
        return False
    stored = conn.execute(
        "SELECT role, content FROM turns WHERE session_id = ? ORDER BY id LIMIT ?",
        (row["id"], n),
    ).fetchall()
    return all(
        s["role"] == m.role and (s["content"] == REDACTED_TEXT or s["content"].strip() == m.content.strip())
        for s, m in zip(stored, prior)
    )


def _as_session(row) -> Session:
    return Session(row["id"], row["client"], row["profile_version_id"], row["logged_count"])


def _lookup(conn, base: str) -> dict:
    rows = conn.execute(
        "SELECT * FROM sessions WHERE key = ? OR substr(key, 1, ?) = ?",
        (base, len(base) + 1, base + "#"),
    ).fetchall()
    return {k: r for r in rows if (k := _fork_index(r["key"], base)) is not None}


def _resolve_once(conn, client: str, base: str, prior: Sequence[ChatMessage]) -> Session:
    with transaction(conn, immediate=True):  # lookup + insert under one write lock
        by_k = _lookup(conn, base)
        for k in sorted(by_k, reverse=True):  # newest fork first
            if _prefix_matches(conn, by_k[k], prior):
                conn.execute("UPDATE sessions SET last_seen_at = ? WHERE id = ?",
                             (now_iso(), by_k[k]["id"]))
                return _as_session(by_k[k])
        k = 1 if not by_k else next(i for i in range(2, len(by_k) + 3) if i not in by_k)
        profile = latest_profile(conn)
        pid = profile.id if profile else None
        now = now_iso()
        cur = conn.execute(
            "INSERT INTO sessions(key, client, started_at, last_seen_at, profile_version_id, logged_count) "
            "VALUES (?,?,?,?,?,0)",
            (base if k == 1 else f"{base}#{k}", client, now, now, pid),
        )
        return Session(cur.lastrowid, client, pid, 0)


def resolve_session(conn, *, client: str, messages: Sequence[ChatMessage],
                    header_session: str | None) -> Session:
    prior = _prior(messages)
    if not prior:
        raise ValueError("request has no non-system messages")
    base = header_session or _base_key(client, prior)
    try:
        return _resolve_once(conn, client, base, prior)
    except sqlite3.IntegrityError:  # key collision with a concurrent creator: re-resolve once
        return _resolve_once(conn, client, base, prior)


def _bump(conn, session_id: int, n: int) -> None:
    conn.execute("UPDATE sessions SET logged_count = logged_count + ?, last_seen_at = ? WHERE id = ?",
                 (n, now_iso(), session_id))


def log_new_messages(conn, embed: DocEmbedder, session: Session,
                     messages: Sequence[ChatMessage]) -> list[int]:
    snap = session.logged_count
    cand = _prior(messages)[snap:]
    vecs = embed([m.content for m in cand]) if cand else []  # CPU work before taking the lock
    with transaction(conn, immediate=True):
        real = conn.execute("SELECT logged_count FROM sessions WHERE id = ?", (session.id,)).fetchone()[0]
        skip = max(real - snap, 0)  # another request already logged these
        ids = [append_turn(conn, embed, session.id, m.role, m.content, vec=v)
               for m, v in list(zip(cand, vecs))[skip:]]
        _bump(conn, session.id, len(ids))
    return ids


def log_reply(conn, embed: DocEmbedder, session: Session, content: str) -> int:
    vec = embed([content])[0]
    with transaction(conn, immediate=True):
        tid = append_turn(conn, embed, session.id, "assistant", content, vec=vec)
        _bump(conn, session.id, 1)
    return tid
