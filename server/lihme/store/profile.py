"""Profile version repository."""

import json
from collections.abc import Sequence

from lihme.store.db import now_iso, transaction
from lihme.store.models import ProfileVersion


def _row(r) -> ProfileVersion:
    return ProfileVersion(r["id"], r["text"], r["token_count"],
                          tuple(json.loads(r["fact_ids_json"])), r["created_at"])


def save_profile_version(conn, text: str, token_count: int, fact_ids: Sequence[int]) -> int:
    with transaction(conn):
        cur = conn.execute(
            "INSERT INTO profile_versions(text, token_count, fact_ids_json, created_at) "
            "VALUES (?,?,?,?)",
            (text, token_count, json.dumps(list(fact_ids)), now_iso()),
        )
    return cur.lastrowid


def latest_profile(conn) -> ProfileVersion | None:
    r = conn.execute("SELECT * FROM profile_versions ORDER BY id DESC LIMIT 1").fetchone()
    return _row(r) if r else None


def get_profile(conn, version_id: int) -> ProfileVersion:
    r = conn.execute("SELECT * FROM profile_versions WHERE id = ?", (version_id,)).fetchone()
    if r is None:
        raise KeyError(f"profile version {version_id} not found")
    return _row(r)
