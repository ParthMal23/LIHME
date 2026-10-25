"""Reconcile extracted candidates against stored facts. Never deletes fact rows."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from lihme.canonical import is_single_valued_attribute
from lihme.consolidate.extract import Candidate
from lihme.runtime.base import ChatMessage, ModelRuntime
from lihme.store.db import transaction
from lihme.store.facts import add_fact, get_fact, retire_fact, supersede_fact
from lihme.store.models import DocEmbedder, Fact, FactInput
from lihme.store.topics import get_or_create_path

log = logging.getLogger(__name__)

MAX_TOKENS = 64
ACTIONS = ("ADD", "UPDATE", "RETIRE", "NOOP")

DECISION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "fact_id": {"type": ["integer", "null"]},
    },
    "required": ["action", "fact_id"],
}

SYSTEM_PROMPT = """\
You reconcile a new memory fact candidate against existing stored facts.
Reply with an action and the id of the existing fact it applies to:
- ADD: the candidate is new information (fact_id null).
- UPDATE: the candidate replaces an existing fact whose value is now outdated.
- RETIRE: the candidate says an existing fact is no longer true.
- NOOP: the candidate repeats an existing fact.
fact_id must be one of the listed ids for UPDATE, RETIRE and NOOP."""


@dataclass(frozen=True)
class Decision:
    action: Literal["ADD", "UPDATE", "RETIRE", "NOOP"]
    fact_id: int | None


@dataclass(frozen=True)
class ApplyResult:
    action: str
    fact_id: int | None
    suggestion_id: int | None


def decide(runtime: ModelRuntime, candidate: Candidate, similar: Sequence[Fact],
           *, cancel: threading.Event | None = None) -> Decision:
    same = [f for f in similar
            if f.status == "active" and f.entity == candidate.entity and f.attribute == candidate.attribute]
    if not same:
        return Decision("ADD", None)  # nothing comparable to replace, repeat or retire
    for f in same:
        if f.value == candidate.value:
            return Decision("NOOP", f.id)
    if is_single_valued_attribute(candidate.attribute):
        return Decision("UPDATE", same[0].id)
    lines = [f"Candidate: {candidate.entity} / {candidate.attribute} = {candidate.value} "
             f"({candidate.statement})", "Existing facts:"]
    lines += [f"[{f.id}] {f.entity} / {f.attribute} = {f.value} ({f.statement})" for f in same]
    # unparseable output (JsonOutputError) propagates: the worker marks the candidate skipped
    reply = runtime.complete_json(
        [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", "\n".join(lines))],
        DECISION_SCHEMA, max_tokens=MAX_TOKENS, cancel=cancel)
    if not isinstance(reply, dict):
        return Decision("ADD", None)
    action, fid = reply.get("action"), reply.get("fact_id")
    ids = {f.id for f in same}
    if action in ("UPDATE", "RETIRE", "NOOP") and (isinstance(fid, bool) or not isinstance(fid, int) or fid not in ids):
        log.warning("reconcile: %s targets unknown fact %r; coercing to ADD", action, fid)
        return Decision("ADD", None)
    if action not in ACTIONS or action == "RETIRE":
        # a candidate is always a positive statement; it cannot say an existing fact is false
        return Decision("ADD", None)
    return Decision(action, None if action == "ADD" else fid)


def _log(conn, kind: str, detail: dict) -> None:
    with transaction(conn):
        conn.execute("INSERT INTO activity_log(kind, detail_json) VALUES (?,?)",
                     (kind, json.dumps(detail)))


def _suggest(conn, fact_id: int, action: str, candidate: Candidate, detail: dict) -> int:
    payload = {**asdict(candidate), "action": action}
    dup = conn.execute(
        "SELECT id FROM suggestions WHERE fact_id=? AND status='pending' "
        "AND json_extract(candidate_json,'$.action')=? AND json_extract(candidate_json,'$.value')=?",
        (fact_id, action, candidate.value)).fetchone()
    if dup is not None:
        return dup[0]
    with transaction(conn):  # suggestion and its log row commit together
        sid = conn.execute("INSERT INTO suggestions(fact_id, candidate_json) VALUES (?,?)",
                           (fact_id, json.dumps(payload))).lastrowid
        _log(conn, "reconcile.suggestion", {**detail, "suggestion_id": sid})
    return sid


def _creator(conn, turn_ids: Sequence[int]) -> str:
    if not turn_ids:
        return "consolidator"
    marks = ",".join("?" * len(turn_ids))
    srcs = {r[0] for r in conn.execute(f"SELECT source FROM turns WHERE id IN ({marks})", tuple(turn_ids))}
    return "mcp" if srcs == {"mcp"} else "consolidator"


def apply_decision(conn, embed: DocEmbedder, candidate: Candidate, decision: Decision) -> ApplyResult:
    action, target = decision.action, decision.fact_id
    if action in ("UPDATE", "RETIRE"):
        try:
            live = target is not None and get_fact(conn, target).status == "active"
        except KeyError:
            live = False
        if not live:
            # a stale RETIRE has nothing left to retire; adding its candidate could store a negation
            degraded = "NOOP" if action == "RETIRE" else "ADD"
            log.warning("reconcile: %s targets missing/inactive fact %r; degrading to %s", action, target, degraded)
            action, target = degraded, None
    detail = {"action": action, "fact_id": target, "entity": candidate.entity,
              "attribute": candidate.attribute, "value": candidate.value}
    if action == "NOOP":
        _log(conn, "reconcile.noop", detail)
        return ApplyResult(action, target, None)
    if action in ("UPDATE", "RETIRE"):
        if get_fact(conn, target).created_by == "user":
            sid = _suggest(conn, target, action, candidate, detail)
            return ApplyResult(action, target, sid)
        if action == "RETIRE":
            retire_fact(conn, target)
            _log(conn, "reconcile.retire", detail)
            return ApplyResult(action, target, None)
    topic_id = get_or_create_path(conn, candidate.topic_path)
    fi = FactInput(candidate.entity, candidate.attribute, candidate.value, candidate.value_type,
                   candidate.statement, candidate.importance, topic_id, candidate.valid_from)
    by = _creator(conn, candidate.source_turn_ids)
    if action == "UPDATE":
        fid = supersede_fact(conn, embed, target, fi, candidate.source_turn_ids, by)
    else:
        fid = add_fact(conn, embed, fi, candidate.source_turn_ids, by)
    # separate audit write: add/supersede embed before BEGIN, so they cannot share an outer transaction
    _log(conn, f"reconcile.{action.lower()}", {**detail, "new_fact_id": fid})
    return ApplyResult(action, fid, None)
