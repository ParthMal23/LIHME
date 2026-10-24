"""Topic tree repository."""

import re

from lihme.store.db import now_iso, transaction
from lihme.store.models import Topic, TopicNode

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _label(raw: str) -> str:
    label = _NON_ALNUM.sub("_", raw.lower()).strip("_")
    if not label:
        raise ValueError(f"topic label {raw!r} has no alphanumeric characters")
    return label


def get_or_create_path(conn, path) -> int:
    labels = [_label(p) for p in path]
    if not labels:
        raise ValueError("topic path must not be empty")
    with transaction(conn):
        parent: int | None = None
        for label in labels:
            row = conn.execute(
                "SELECT id FROM topics WHERE label = ? AND parent_id IS ?", (label, parent)
            ).fetchone()
            if row is None:
                cur = conn.execute(
                    "INSERT INTO topics(parent_id, label) VALUES (?,?)", (parent, label)
                )
                parent = cur.lastrowid
            else:
                parent = row[0]
    return parent


def topic_tree(conn) -> list[TopicNode]:
    """Forest of topics; fact_count is the number of active facts directly in each topic."""
    rows = conn.execute("SELECT id, parent_id, label, summary FROM topics ORDER BY id").fetchall()
    counts = {
        r[0]: r[1]
        for r in conn.execute(
            "SELECT topic_id, COUNT(*) FROM facts WHERE status = 'active' "
            "AND topic_id IS NOT NULL GROUP BY topic_id"
        )
    }
    by_parent: dict[int | None, list] = {}
    for r in rows:
        by_parent.setdefault(r["parent_id"], []).append(r)

    def build(r) -> TopicNode:
        kids = tuple(build(c) for c in by_parent.get(r["id"], ()))
        return TopicNode(Topic(r["id"], r["parent_id"], r["label"], r["summary"]),
                         kids, counts.get(r["id"], 0))

    return [build(r) for r in by_parent.get(None, ())]


def move_fact(conn, fact_id: int, topic_id: int) -> None:
    with transaction(conn):
        if not conn.execute("SELECT 1 FROM topics WHERE id = ?", (topic_id,)).fetchone():
            raise KeyError(f"topic {topic_id} not found")
        cur = conn.execute(
            "UPDATE facts SET topic_id = ?, updated_at = ? WHERE id = ?",
            (topic_id, now_iso(), fact_id),
        )
        if cur.rowcount == 0:
            raise KeyError(f"fact {fact_id} not found")
