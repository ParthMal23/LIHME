"""Load the fictional seed persona straight into the store (no LLM involved)."""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lihme.store.db import transaction
from lihme.store.facts import add_fact, supersede_fact
from lihme.store.models import DocEmbedder, FactInput
from lihme.store.topics import get_or_create_path
from lihme.store.turns import append_turn

TURN_GAP = timedelta(minutes=2)


@dataclass(frozen=True)
class SeedResult:
    sessions: int
    turns: int
    facts: int


def default_seed_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "seed" / "aarav"


def _utc(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat(timespec="seconds")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_seed_direct(conn, embed: DocEmbedder, seed_dir: Path) -> SeedResult:
    """Insert sessions, turns (source='seed') and answer-key facts (created_by='import').

    A retired answer-key entry and the active entry with the same (entity, attribute)
    form a change: the retired fact is added first, then superseded by the active one.
    """
    turn_ids: dict[tuple[str, int], int] = {}
    turn_times: dict[tuple[str, int], str] = {}
    sessions = sorted(seed_dir.joinpath("sessions").glob("*.json"))
    for path in sessions:
        s = _load(path)
        started = datetime.fromisoformat(s["started_at"])
        with transaction(conn):
            sid = conn.execute(
                "INSERT INTO sessions(key, client, started_at, last_seen_at) VALUES (?,?,?,?)",
                (f"seed-{s['session']}", s["client"], _utc(started),
                 _utc(started + TURN_GAP * (len(s["turns"]) - 1))),
            ).lastrowid
        for i, t in enumerate(s["turns"]):
            at = _utc(started + TURN_GAP * i)
            tid = append_turn(conn, embed, sid, t["role"], t["content"], "seed", at)
            turn_ids[(s["session"], i)] = tid
            turn_times[(s["session"], i)] = at

    key = _load(seed_dir / "answer_key.json")
    retired = {}
    for e in key:
        if e["status"] == "retired":
            pair = (e["entity"], e["attribute"])
            if pair in retired:
                raise ValueError(f"two retired entries for {pair}")
            retired[pair] = e
    superseded = set()

    def build(e) -> tuple[FactInput, int]:
        ref = (e["source"]["session"], e["source"]["turn_index"])
        topic = get_or_create_path(conn, e["topic_path"])
        fi = FactInput(e["entity"], e["attribute"], e["value"], e["value_type"], e["statement"],
                       e["importance"], topic, e.get("valid_from") or turn_times[ref])
        return fi, turn_ids[ref]

    for e in key:
        if e["status"] == "retired":
            continue
        fi, tid = build(e)
        pair = (e["entity"], e["attribute"])
        old = retired.get(pair)
        if old is None:
            add_fact(conn, embed, fi, [tid], "import")
            continue
        if pair in superseded:
            raise ValueError(f"two active entries replace the retired fact {pair}")
        superseded.add(pair)
        old_fi, old_tid = build(old)
        old_id = add_fact(conn, embed, old_fi, [old_tid], "import")
        supersede_fact(conn, embed, old_id, fi, [tid], "import")
        with transaction(conn):  # valid_to is when the new value began, not the load time
            conn.execute("UPDATE facts SET valid_to = ? WHERE id = ?", (fi.valid_from, old_id))
    if set(retired) != superseded:
        raise ValueError(f"retired facts without an active replacement: {set(retired) - superseded}")
    return SeedResult(len(sessions), len(turn_ids), len(key))
