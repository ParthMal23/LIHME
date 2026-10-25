"""Replay the seed sessions as logged turns, consolidate them, and score against the answer key."""

import json
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

from lihme.canonical import canonicalize_attribute, canonicalize_entity, normalize_fact_value
from lihme.seed import TURN_GAP, _utc
from lihme.store.db import connect, transaction
from lihme.store.turns import append_turn

Triple = tuple[str, str, str]


@dataclass(frozen=True)
class ReplayReport:
    matched: int
    expected: int
    missing: tuple[str, ...]
    extra: tuple[str, ...]

    @property
    def score(self) -> float:
        return self.matched / self.expected if self.expected else 1.0

    def format(self) -> str:
        lines = [f"matched {self.matched}/{self.expected} ({self.score:.0%})"]
        lines += [f"  missing: {m}" for m in self.missing]
        lines += [f"  extra: {x}" for x in self.extra]
        return "\n".join(lines)


def triple(entity: str, attribute: str, value: str, value_type: str | None) -> Triple:
    attr = canonicalize_attribute(attribute)
    return canonicalize_entity(entity), attr, normalize_fact_value(value, value_type, attr)


def _fmt(t: Triple) -> str:
    return "/".join(t)


def match_facts(key: list[dict], db_rows) -> ReplayReport:
    """Compare active key facts to active DB facts (rows of entity, attribute, value, value_type)."""
    expected = {triple(e["entity"], e["attribute"], e["value"], e.get("value_type"))
                for e in key if e["status"] == "active"}
    actual = {triple(*r) for r in db_rows}
    return ReplayReport(len(expected & actual), len(expected),
                        tuple(sorted(map(_fmt, expected - actual))),
                        tuple(sorted(map(_fmt, actual - expected))))


def log_sessions(db_path: Path, embed, seed_dir: Path, only: tuple[str, ...] | None = None) -> None:
    """Log seed sessions as source='seed' turns, timestamps from started_at + 2 min * index."""
    conn = connect(db_path)
    try:
        for path in sorted(seed_dir.joinpath("sessions").glob("*.json")):
            s = json.loads(path.read_text(encoding="utf-8"))
            if only is not None and s["session"] not in only:
                continue
            started = datetime.fromisoformat(s["started_at"])
            with transaction(conn):
                sid = conn.execute(
                    "INSERT INTO sessions(key, client, started_at, last_seen_at) VALUES (?,?,?,?)",
                    (f"seed-{s['session']}", s["client"], _utc(started),
                     _utc(started + TURN_GAP * (len(s["turns"]) - 1)))).lastrowid
            for i, t in enumerate(s["turns"]):
                append_turn(conn, embed, sid, t["role"], t["content"], "seed", _utc(started + TURN_GAP * i))
    finally:
        conn.close()


def score_db(db_path: Path, seed_dir: Path) -> ReplayReport:
    conn = connect(db_path)
    try:
        rows = conn.execute("SELECT entity, attribute, value, value_type FROM facts WHERE status='active'").fetchall()
    finally:
        conn.close()
    key = json.loads((seed_dir / "answer_key.json").read_text(encoding="utf-8"))
    return match_facts(key, [tuple(r) for r in rows])


def replay_seed(conn_path: Path, runtime, gate, settings, seed_dir: Path) -> ReplayReport:
    from lihme.consolidate.worker import run_consolidation

    log_sessions(conn_path, partial(runtime.embed, kind="document"), seed_dir)
    run_consolidation(conn_path, runtime, gate, settings)
    return score_db(conn_path, seed_dir)
