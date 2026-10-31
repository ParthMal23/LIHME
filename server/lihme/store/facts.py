"""Fact repository: add, supersede, retire, delete (with purge), list, history, similar."""

from collections.abc import Sequence
from dataclasses import replace

import sqlite_vec

from lihme.store.db import now_iso, transaction
from lihme.store.models import DocEmbedder, Fact, FactInput
from lihme.store.turns import redact_in_tx

STATUSES = ("active", "retired", "deleted")
CREATORS = ("consolidator", "user", "import", "mcp")


def _fact(conn, r) -> Fact:
    srcs = tuple(x[0] for x in conn.execute(
        "SELECT turn_id FROM fact_sources WHERE fact_id = ? ORDER BY turn_id", (r["id"],)))
    return Fact(
        r["id"], r["entity"], r["attribute"], r["value"], r["value_type"], r["statement"],
        r["importance"], r["status"], r["valid_from"], r["valid_to"], r["supersedes_id"],
        r["topic_id"], r["created_by"], r["created_at"], r["updated_at"],
        r["last_recalled_at"], srcs,
    )


def _check_creator(created_by: str) -> None:
    if created_by not in CREATORS:
        raise ValueError(f"created_by must be one of {CREATORS}, got {created_by!r}")


def _insert(conn, vec, fact: FactInput, sources, created_by, supersedes_id) -> int:
    now = now_iso()
    cur = conn.execute(
        "INSERT INTO facts(entity, attribute, value, value_type, statement, importance, "
        "valid_from, supersedes_id, topic_id, created_by, created_at, updated_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (fact.entity, fact.attribute, fact.value, fact.value_type, fact.statement,
         fact.importance, fact.valid_from or now, supersedes_id, fact.topic_id,
         created_by, now, now),
    )
    fid = cur.lastrowid
    conn.execute("INSERT INTO fact_vec(fact_id, embedding) VALUES (?, ?)",
                 (fid, sqlite_vec.serialize_float32(vec)))
    for tid in sorted(set(sources)):
        conn.execute("INSERT INTO fact_sources(fact_id, turn_id) VALUES (?,?)", (fid, tid))
    return fid


def add_fact(conn, embed: DocEmbedder, fact: FactInput, source_turn_ids: Sequence[int],
             created_by: str) -> int:
    _check_creator(created_by)
    vec = embed([fact.statement])[0]  # before BEGIN
    with transaction(conn):
        return _insert(conn, vec, fact, source_turn_ids, created_by, None)


def supersede_fact(conn, embed: DocEmbedder, old_id: int, fact: FactInput,
                   source_turn_ids: Sequence[int], created_by: str) -> int:
    _check_creator(created_by)
    vec = embed([fact.statement])[0]
    with transaction(conn):
        old = conn.execute("SELECT status, topic_id FROM facts WHERE id = ?", (old_id,)).fetchone()
        if old is None:
            raise KeyError(f"fact {old_id} not found")
        if old["status"] != "active":
            raise ValueError(f"fact {old_id} is {old['status']}, only active facts can be superseded")
        now = now_iso()
        conn.execute("UPDATE facts SET status='retired', valid_to=?, updated_at=? WHERE id=?",
                     (now, now, old_id))
        if fact.topic_id is None:
            fact = replace(fact, topic_id=old["topic_id"])
        return _insert(conn, vec, fact, source_turn_ids, created_by, old_id)


def retire_fact(conn, fact_id: int) -> None:
    with transaction(conn):
        now = now_iso()
        cur = conn.execute(
            "UPDATE facts SET status='retired', valid_to=COALESCE(valid_to, ?), updated_at=? "
            "WHERE id=? AND status='active'", (now, now, fact_id))
        if cur.rowcount == 0 and not conn.execute(
                "SELECT 1 FROM facts WHERE id=?", (fact_id,)).fetchone():
            raise KeyError(f"fact {fact_id} not found")


def delete_fact(conn, fact_id: int, redact_sources: bool) -> None:
    with transaction(conn):
        if not conn.execute("SELECT 1 FROM facts WHERE id=?", (fact_id,)).fetchone():
            raise KeyError(f"fact {fact_id} not found")
        conn.execute("UPDATE facts SET statement='', value='', status='deleted', updated_at=? "
                     "WHERE id=?", (now_iso(), fact_id))
        conn.execute("DELETE FROM fact_vec WHERE fact_id = ?", (fact_id,))
        if redact_sources:
            turn_ids = [r[0] for r in conn.execute(
                "SELECT turn_id FROM fact_sources WHERE fact_id = ?", (fact_id,))]
            for tid in turn_ids:
                shared = conn.execute(
                    "SELECT 1 FROM fact_sources s JOIN facts f ON f.id = s.fact_id "
                    "WHERE s.turn_id = ? AND s.fact_id != ? AND f.status != 'deleted'",
                    (tid, fact_id)).fetchone()
                if not shared:
                    redact_in_tx(conn, tid)


def get_fact(conn, fact_id: int) -> Fact:
    r = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
    if r is None:
        raise KeyError(f"fact {fact_id} not found")
    return _fact(conn, r)


def list_facts(conn, *, status: str = "active", topic_id: int | None = None,
               limit: int = 100, offset: int = 0) -> list[Fact]:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
    sql, args = "SELECT * FROM facts WHERE status = ?", [status]
    if topic_id is not None:
        sql += " AND topic_id = ?"
        args.append(topic_id)
    rows = conn.execute(sql + " ORDER BY id LIMIT ? OFFSET ?", (*args, limit, offset)).fetchall()
    return [_fact(conn, r) for r in rows]


def history(conn, fact_id: int) -> list[Fact]:
    """The fact followed by everything it superseded, newest first."""
    chain, seen, cur = [], set(), fact_id
    while cur is not None and cur not in seen:
        seen.add(cur)
        f = get_fact(conn, cur)
        chain.append(f)
        cur = f.supersedes_id
    return chain


def similar_facts(conn, embedding: Sequence[float], *, entity: str | None,
                  attribute: str | None, k: int = 10) -> list[Fact]:
    """Active facts: exact entity+attribute matches first, then nearest by vector."""
    ids: list[int] = []
    if entity is not None and attribute is not None:
        ids += [r[0] for r in conn.execute(
            "SELECT id FROM facts WHERE entity=? AND attribute=? AND status='active' "
            "ORDER BY id DESC", (entity, attribute))]
    # vec0 KNN cannot filter on another table: over-fetch, then filter to active
    hits = conn.execute(
        "SELECT fact_id FROM fact_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        (sqlite_vec.serialize_float32(list(embedding)), k * 3)).fetchall()
    ids += [h[0] for h in hits]
    out: list[Fact] = []
    seen: set[int] = set()
    for fid in ids:
        if fid in seen:
            continue
        seen.add(fid)
        r = conn.execute("SELECT * FROM facts WHERE id=? AND status='active'", (fid,)).fetchone()
        if r is not None:
            out.append(_fact(conn, r))
        if len(out) == k:
            break
    return out


def nearest_of_entity(conn, embedding: Sequence[float], entity: str, k: int = 5) -> list[Fact]:
    """The k active facts of one entity nearest to `embedding` (exact scan over that entity's facts)."""
    rows = conn.execute(
        "SELECT f.* FROM facts f JOIN fact_vec v ON v.fact_id = f.id WHERE f.entity=? AND f.status='active' "
        "ORDER BY vec_distance_l2(v.embedding, ?), f.id LIMIT ?",
        (entity, sqlite_vec.serialize_float32(list(embedding)), k)).fetchall()
    return [_fact(conn, r) for r in rows]


def mark_recalled(conn, fact_ids: Sequence[int]) -> None:
    with transaction(conn):
        now = now_iso()
        for fid in fact_ids:
            conn.execute("UPDATE facts SET last_recalled_at=? WHERE id=?", (now, fid))
