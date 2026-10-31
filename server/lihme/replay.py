"""Replay the seed sessions as logged turns, consolidate them, and score against the answer key."""

import json
import re
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

from lihme.runs import finish_run, start_run
from lihme.canonical import (canonicalize_attribute, canonicalize_entity, content_words, normalize_fact_value,
                             split_entity)
from lihme.seed import TURN_GAP, _utc
from lihme.store.db import connect, transaction
from lihme.store.turns import append_turn

Triple = tuple[str, str, str]
JACCARD_MIN = 0.5
_NUM = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class ReplayReport:
    matched: int
    expected: int
    label_agreement: int
    missing: tuple[str, ...]
    extra: tuple[str, ...]

    @property
    def score(self) -> float:
        return self.matched / self.expected if self.expected else 1.0

    def format(self) -> str:
        lines = [f"matched {self.matched}/{self.expected} ({self.score:.0%}), "
                 f"label agreement {self.label_agreement}/{self.matched}"]
        lines += [f"  missing: {m}" for m in self.missing]
        lines += [f"  extra: {x}" for x in self.extra]
        return "\n".join(lines)


def triple(entity: str, attribute: str, value: str, value_type: str | None) -> Triple:
    attr = canonicalize_attribute(attribute)
    # the key is keyed by relation (`friend`); a stored person key (`friend:kabir`) scores by its relation
    return split_entity(canonicalize_entity(entity))[0], attr, normalize_fact_value(value, value_type, attr)


def _fmt(t: Triple) -> str:
    return "/".join(t)


def _similarity(a: str, b: str) -> float:
    """1.0 when the numbers (dates included) are equal, else content-word Jaccard; 0 for unrelated."""
    a, b = normalize_fact_value(a, None, ""), normalize_fact_value(b, None, "")
    na, nb = _NUM.findall(a), _NUM.findall(b)
    if na and na == nb:
        return 1.0
    wa, wb = content_words(a), content_words(b)
    if not (wa or wb):
        return float(a == b)
    return len(wa & wb) / len(wa | wb)


def values_match(a: str, b: str) -> bool:
    return _similarity(a, b) >= JACCARD_MIN


def match_facts(key: list[dict], db_rows) -> ReplayReport:
    """Label-agnostic: a key fact matches an active DB fact (rows of entity, attribute, value, value_type)
    with the same canonical entity and a matching value. Greedy best-first; each fact matches once."""
    expected = sorted({triple(e["entity"], e["attribute"], e["value"], e.get("value_type"))
                       for e in key if e["status"] == "active"})
    actual = sorted({triple(*r) for r in db_rows})
    pairs = sorted(((_similarity(k[2], d[2]), k[1] == d[1], i, j)
                    for i, k in enumerate(expected) for j, d in enumerate(actual) if k[0] == d[0]),
                   key=lambda p: (-p[0], not p[1], p[2], p[3]))
    used_k: set[int] = set()
    used_d: set[int] = set()
    agree = 0
    for sim, same_label, i, j in pairs:
        if sim < JACCARD_MIN or i in used_k or j in used_d:
            continue
        used_k, used_d, agree = used_k | {i}, used_d | {j}, agree + same_label
    return ReplayReport(len(used_k), len(expected), agree,
                        tuple(_fmt(t) for i, t in enumerate(expected) if i not in used_k),
                        tuple(_fmt(t) for j, t in enumerate(actual) if j not in used_d))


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

    manifest = start_run("seed_replay", conn_path, seed_dir, getattr(runtime, "model_id", "unknown"))
    try:
        log_sessions(conn_path, partial(runtime.embed, kind="document"), seed_dir)
        run_consolidation(conn_path, runtime, gate, settings)
        report = score_db(conn_path, seed_dir)
    except BaseException:
        finish_run(manifest, "failed")
        raise
    finish_run(manifest, "done", report)
    return report
