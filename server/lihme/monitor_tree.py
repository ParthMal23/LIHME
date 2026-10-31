"""Topic tree with facts for the monitor, read from a database opened read-only."""

import sqlite3
from pathlib import Path

_FACT_COLS = ("id, entity, attribute, value, statement, importance, status, created_by, "
              "supersedes_id, created_at, topic_id")


def connect_ro(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=1.0)
    conn.row_factory = sqlite3.Row
    return conn


def _node(id_, label, facts, children) -> dict:
    count = sum(f["status"] == "active" for f in facts) + sum(c["count"] for c in children)
    return {"id": id_, "label": label, "count": count, "facts": facts, "children": children}


def read_tree(db_path: str) -> dict:
    conn = connect_ro(db_path)
    try:
        topics = [dict(r) for r in conn.execute("SELECT id, parent_id, label FROM topics ORDER BY id")]
        rows = [dict(r) for r in conn.execute(
            f"SELECT {_FACT_COLS} FROM facts WHERE status IN ('active','retired') ORDER BY id DESC")]
    finally:
        conn.close()
    replaced_by = {f["supersedes_id"]: f["id"] for f in rows if f["supersedes_id"]}
    facts = [{**f, "replaced_by": replaced_by.get(f["id"])} for f in rows]
    ids = {t["id"] for t in topics}
    by_topic: dict = {}
    for f in facts:
        by_topic.setdefault(f["topic_id"] if f["topic_id"] in ids else None, []).append(f)
    kids: dict = {}
    for t in topics:
        kids.setdefault(t["parent_id"] if t["parent_id"] in ids else None, []).append(t)

    def build(t: dict, path: frozenset) -> dict:
        path = path | {t["id"]}  # guards against parent cycles
        sub = [build(c, path) for c in kids.get(t["id"], []) if c["id"] not in path]
        return _node(t["id"], t["label"], by_topic.get(t["id"], []), sub)

    roots = [build(t, frozenset()) for t in kids.get(None, [])]
    if by_topic.get(None):
        roots.append(_node("unfiled", "Unfiled", by_topic[None], []))
    return {"roots": roots}
