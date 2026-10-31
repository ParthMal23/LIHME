"""Reconcile extracted candidates against stored facts. Never deletes fact rows."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Literal

from lihme.consolidate.chunking import split_turn
from lihme.consolidate.extract import Candidate
from lihme.consolidate.people import names_self
from lihme.runtime.base import ChatMessage, ModelRuntime
from lihme.store.db import transaction
from lihme.store.facts import add_fact, get_fact, retire_fact, supersede_fact
from lihme.store.models import DocEmbedder, Fact, FactInput
from lihme.store.topics import get_or_create_path

log = logging.getLogger(__name__)

MAX_TOKENS = 64
ACTIONS = ("ADD", "UPDATE", "NOOP")
RELATED_K = 5  # nearest same-entity facts with another label, offered so label drift still reconciles
TURN_TOKENS = 300  # the user's words shown to the model are clipped to about this many tokens

DECISION_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "fact_id": {"type": ["integer", "null"]},
    },
    "required": ["action", "fact_id"],
}

SYSTEM_PROMPT = """A new fact about a person arrived, with the user's own words. Stored facts about the same person are listed with their labels; a label may differ from the new one.
Decide what the new fact means for them:
- UPDATE: it is the same kind of fact as a stored one, even under another label, and the user's words say the value changed, so it replaces it (fact_id = the stored fact it replaces).
- NOOP: it says the same thing as a stored one, even under another label (fact_id = that fact).
- ADD: it is a different kind of fact, or a second value true at the same time (fact_id null).
A candidate marked ENDED says something stopped being true: answer NOOP with the id of the stored fact that ended, or ADD if none of them did.

Example of a replacement:
User said: "We finally moved to Lisbon last month."
Candidate: user / home_city = lisbon (The user moved to Lisbon.)
Stored facts:
[4] user / city = porto (The user lives in Porto.)
[9] user / job = baker (The user is a baker.)
{"action":"UPDATE","fact_id":4}

Example of a second value:
User said: "I also took up swimming."
Candidate: user / hobby = swimming (The user enjoys swimming.)
Stored facts:
[7] user / hobby = chess (The user plays chess.)
{"action":"ADD","fact_id":null}

Example of an ended fact:
User said: "I'm not in the rowing club anymore."
Candidate (ENDED): user / club = rowing club (The user is no longer in the rowing club.)
Stored facts:
[3] user / sports_club = rowing club (The user is in the rowing club.)
{"action":"NOOP","fact_id":3}"""


@dataclass(frozen=True)
class Decision:
    action: Literal["ADD", "UPDATE", "RETIRE", "NOOP"]  # RETIRE: an ended candidate, or the API
    fact_id: int | None
    suggest: bool = False  # route to a suggestion whatever the target's owner
    note: str | None = None  # why, recorded in activity_log


@dataclass(frozen=True)
class ApplyResult:
    action: str
    fact_id: int | None
    suggestion_id: int | None


def _offered(candidate: Candidate, similar: Sequence[Fact]) -> tuple[list[Fact], list[Fact]]:
    """Active facts of the candidate's entity: same attribute, and up to RELATED_K with another one
    (`similar` lists exact-key facts first, then nearest by vector)."""
    mine = [f for f in similar if f.status == "active" and f.entity == candidate.entity]
    same = [f for f in mine if f.attribute == candidate.attribute]
    return same, [f for f in mine if f.attribute != candidate.attribute][:RELATED_K]


def _line(f) -> str:
    return f"{f.entity} / {f.attribute} = {f.value} ({f.statement})"


def _ask(runtime, candidate: Candidate, offered: Sequence[Fact], turn_text: str, cancel) -> dict:
    words = split_turn(" ".join(turn_text.split()), runtime.count_tokens, TURN_TOKENS)[0] if turn_text.strip() else ""
    mark = " (ENDED)" if candidate.ended else ""
    lines = [f'User said: "{words}"', f"Candidate{mark}: {_line(candidate)}", "Stored facts:",
             *(f"[{f.id}] {_line(f)}" for f in offered)]
    # unparseable output (JsonOutputError) propagates: the worker marks the candidate skipped
    reply = runtime.complete_json(
        [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", "\n".join(lines))],
        DECISION_SCHEMA, max_tokens=MAX_TOKENS, cancel=cancel)
    return reply if isinstance(reply, dict) else {}


def _decide(runtime, candidate: Candidate, similar: Sequence[Fact], turn_text: str, cancel) -> Decision:
    same, related = _offered(candidate, similar)
    equal = next((f for f in same if f.value == candidate.value), None)
    if equal is not None:
        return Decision("RETIRE" if candidate.ended else "NOOP", equal.id)
    offered = [*same, *related]
    if not offered:
        # nothing comparable: a positive fact is new; an ended one has nothing to retire
        return Decision("NOOP", None, note="ended: no stored fact to retire") if candidate.ended \
            else Decision("ADD", None)
    reply = _ask(runtime, candidate, offered, turn_text, cancel)
    action, fid = reply.get("action"), reply.get("fact_id")
    targeted = action in ("UPDATE", "NOOP")
    if targeted and (isinstance(fid, bool) or not isinstance(fid, int) or fid not in {f.id for f in offered}):
        log.warning("reconcile: %s targets fact %r outside the offered list; NOOP", action, fid)
        return Decision("NOOP", None, note=f"{action} targeted fact {fid!r} outside the offered list")
    if candidate.ended:
        return Decision("RETIRE", fid) if targeted else Decision("NOOP", None, note="ended: no stored fact matched")
    if action not in ACTIONS:
        return Decision("ADD", None)
    return Decision(action, None if action == "ADD" else fid)


def decide(runtime: ModelRuntime, candidate: Candidate, similar: Sequence[Fact], *, turn_text: str = "",
           cancel: threading.Event | None = None) -> Decision:
    """`turn_text` is the source turn (the user's own words). A `user/name` candidate whose turn has no
    first-person naming phrase for it never changes the store silently: it becomes a suggestion."""
    d = _decide(runtime, candidate, similar, turn_text, cancel)
    if (candidate.entity, candidate.attribute) == ("user", "name") and d.action != "NOOP" \
            and not names_self(turn_text, candidate.value):
        return replace(d, suggest=True, note="user name without a first-person naming phrase")
    return d


def _log(conn, kind: str, detail: dict) -> None:
    with transaction(conn):
        conn.execute("INSERT INTO activity_log(kind, detail_json) VALUES (?,?)",
                     (kind, json.dumps(detail)))


def _suggest(conn, fact_id: int | None, action: str, candidate: Candidate, detail: dict) -> int:
    payload = {**asdict(candidate), "action": action}
    dup = conn.execute(
        "SELECT id FROM suggestions WHERE fact_id IS ? AND status='pending' "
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


def _same_key(conn, candidate: Candidate, user_only: bool) -> int | None:
    row = conn.execute(
        "SELECT id FROM facts WHERE entity=? AND attribute=? AND status='active'"
        + (" AND created_by='user'" if user_only else "") + " ORDER BY id DESC LIMIT 1",
        (candidate.entity, candidate.attribute)).fetchone()
    return row[0] if row else None


def _suggest_on(conn, candidate: Candidate, decision: Decision, target: int | None):
    """The fact a suggestion attaches to, or None to write directly. Any outcome but NOOP becomes a
    suggestion when the target or any same-key active fact is user-owned, or when decide() asked for one."""
    if target is not None and get_fact(conn, target).created_by == "user":
        return True, target
    owned = _same_key(conn, candidate, user_only=True)
    if owned is not None:
        return True, owned
    if decision.suggest:
        return True, target if target is not None else _same_key(conn, candidate, user_only=False)
    return False, None


def apply_decision(conn, embed: DocEmbedder, candidate: Candidate, decision: Decision) -> ApplyResult:
    """Writes never delete: UPDATE supersedes, RETIRE retires. User-owned facts are only ever suggested on."""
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
    if candidate.ended and action in ("ADD", "UPDATE"):
        action, target = "NOOP", None  # an ended candidate states a negation: never stored as a fact
    detail = {"action": action, "fact_id": target, "entity": candidate.entity,
              "attribute": candidate.attribute, "value": candidate.value,
              **({"note": decision.note} if decision.note else {})}
    if action == "NOOP":
        _log(conn, "reconcile.noop", detail)
        return ApplyResult(action, target, None)
    suggest, on = _suggest_on(conn, candidate, decision, target)
    if suggest:
        return ApplyResult(action, target, _suggest(conn, on, action, candidate, detail))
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
