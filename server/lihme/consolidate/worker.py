"""Idle consolidation: turns -> candidates -> reconciled facts -> profile. Resumable."""

from __future__ import annotations

import json
import logging
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from lihme.config import Settings
from lihme.consolidate.extract import Candidate, KnownLabels, extract_candidates
from lihme.consolidate.people import attach_person
from lihme.consolidate.profile_build import build_profile
from lihme.consolidate.reconcile import RELATED_K, apply_decision, decide
from lihme.runtime.base import Cancelled, RuntimeFailure
from lihme.runtime.gate import RuntimeGate
from lihme.store.backup import backup
from lihme.store.db import connect, transaction
from lihme.store.facts import nearest_of_entity, similar_facts
from lihme.store.models import Fact, Turn
from lihme.store.turns import get_turn, last_turn_before, turns_after

log = logging.getLogger(__name__)

MAX_USER_TURNS_PER_BATCH = 1
KNOWN_ATTRIBUTES = 30
KNOWN_ENTITIES = 10

_PENDING = "SELECT 1 FROM consolidation_candidates WHERE status='pending'"
_UNSEEN = ("SELECT 1 FROM sessions s WHERE EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id "
           "AND t.id > COALESCE(s.consolidated_through_turn_id, 0))")


def _transient(e: BaseException) -> bool:
    """Retry next idle period instead of skipping: the backend or a busy DB failed, not the input.
    Other OperationalErrors (schema, vec dimension) are deterministic and skip like any poison item."""
    if isinstance(e, sqlite3.OperationalError):
        msg = str(e).lower()
        return "locked" in msg or "busy" in msg
    return isinstance(e, (RuntimeFailure, ConnectionError))
_COUNT_KEY = {"ADD": "added", "UPDATE": "updated", "RETIRE": "retired", "NOOP": "noops"}


@dataclass(frozen=True)
class RunSummary:
    sessions: int = 0
    added: int = 0
    updated: int = 0
    retired: int = 0
    noops: int = 0
    skipped: int = 0
    suggestions: int = 0
    cancelled: bool = False
    error: str | None = None  # a transient failure ended the run early


def has_work(db_path: Path) -> bool:
    conn = connect(db_path)
    try:
        return (conn.execute(f"{_PENDING} LIMIT 1").fetchone() is not None
                or conn.execute(f"{_UNSEEN} LIMIT 1").fetchone() is not None)
    finally:
        conn.close()


def _session_has_work(conn, sid: int) -> bool:
    return (conn.execute(f"{_PENDING} AND session_id=? LIMIT 1", (sid,)).fetchone() is not None
            or conn.execute(f"{_UNSEEN} AND s.id=? LIMIT 1", (sid,)).fetchone() is not None)


def _batches(turns: list[Turn]) -> list[list[Turn]]:
    """Batches of up to MAX_USER_TURNS_PER_BATCH user turns; assistant turns ride along."""
    out: list[list[Turn]] = []
    cur: list[Turn] = []
    users = 0
    for t in turns:
        cur = [*cur, t]
        users += t.role == "user"
        if users == MAX_USER_TURNS_PER_BATCH:
            out, cur, users = [*out, cur], [], 0
    return [*out, cur] if cur else out


def _log(conn, kind: str, detail: dict) -> None:
    with transaction(conn):
        conn.execute("INSERT INTO activity_log(kind, detail_json) VALUES (?,?)", (kind, json.dumps(detail)))


def _pointer(conn, sid: int) -> int:
    return conn.execute("SELECT COALESCE(consolidated_through_turn_id, 0) FROM sessions WHERE id=?",
                        (sid,)).fetchone()[0]


def _set_pointer(conn, sid: int, turn_id: int) -> None:
    with transaction(conn):
        conn.execute("UPDATE sessions SET consolidated_through_turn_id=? WHERE id=?", (turn_id, sid))


def _advance(conn, sid: int) -> None:
    """Move the pointer over every leading range whose rows are all done or skipped."""
    cur = _pointer(conn, sid)
    rows = conn.execute(
        "SELECT through_turn_id, SUM(status='pending') FROM consolidation_candidates "
        "WHERE session_id=? AND through_turn_id>? GROUP BY through_turn_id ORDER BY through_turn_id",
        (sid, cur)).fetchall()
    target = cur
    for through, pending in rows:
        if pending:
            break
        target = through
    if target != cur:
        _set_pointer(conn, sid, target)


def _to_candidate(raw: str) -> Candidate:
    d = json.loads(raw)
    return Candidate(**{**d, "topic_path": tuple(d["topic_path"]), "source_turn_ids": tuple(d["source_turn_ids"])})


def _turn_text(conn, turn_ids) -> str:
    """The candidate's source turns: the user's own words, for the reconcile decision."""
    out = []
    for tid in turn_ids:
        try:
            out = [*out, get_turn(conn, tid).content]
        except KeyError:
            continue
    return "\n".join(out)


def _comparable(conn, cand: Candidate, vec) -> list[Fact]:
    """Same-key facts and vector neighbours, plus the nearest facts of the candidate's own entity."""
    facts = [*similar_facts(conn, vec, entity=cand.entity, attribute=cand.attribute),
             *nearest_of_entity(conn, vec, cand.entity, RELATED_K)]
    return list({f.id: f for f in facts}.values())


def _context(conn, sid: int, batch: list[Turn]) -> tuple[Turn, ...]:
    """The previous user turn and the previous assistant turn before the batch's first user turn."""
    first = next((t.id for t in batch if t.role == "user"), None)
    if first is None:
        return ()
    found = (last_turn_before(conn, sid, first, role) for role in ("user", "assistant"))
    return tuple(sorted((t for t in found if t is not None), key=lambda t: t.id))


def _process_row(conn, runtime, cancel, counts: Counter, row_id: int, raw: str) -> None:
    if cancel.is_set():
        raise Cancelled()
    status, detail = "done", None
    try:
        cand = attach_person(conn, _to_candidate(raw))
        vec = runtime.embed([cand.statement], "document")[0]
        decision = decide(runtime, cand, _comparable(conn, cand, vec),
                          turn_text=_turn_text(conn, cand.source_turn_ids), cancel=cancel)
        res = apply_decision(conn, lambda t: runtime.embed(t, "document"), cand, decision)
        counts["suggestions" if res.suggestion_id is not None else _COUNT_KEY[res.action]] += 1
    except Cancelled:
        raise
    except Exception as e:  # poison candidate: record it and move on
        if _transient(e):
            raise
        status, detail = "skipped", _err(e)
        counts["skipped"] += 1
        _log(conn, "consolidate.skip", {"candidate_id": row_id, "error": detail})
    with transaction(conn):
        conn.execute("UPDATE consolidation_candidates SET status=?, detail=? WHERE id=?", (status, detail, row_id))


def _process_pending(conn, runtime, cancel, counts: Counter, sid: int) -> None:
    rows = conn.execute("SELECT id, candidate_json FROM consolidation_candidates "
                        "WHERE session_id=? AND status='pending' ORDER BY id", (sid,)).fetchall()
    for row_id, raw in rows:
        _process_row(conn, runtime, cancel, counts, row_id, raw)
    _advance(conn, sid)


def _top_labels(conn, column: str, limit: int) -> tuple[str, ...]:
    rows = conn.execute(f"SELECT {column}, COUNT(*) n FROM facts WHERE status='active' "
                        f"GROUP BY {column} ORDER BY n DESC, {column} LIMIT ?", (limit,))
    return tuple(r[0] for r in rows)


def known_labels(conn) -> KnownLabels:
    """The most used active-fact labels in this store, so the model reuses rather than re-coins them."""
    return KnownLabels(_top_labels(conn, "entity", KNOWN_ENTITIES), _top_labels(conn, "attribute", KNOWN_ATTRIBUTES))


def _err(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"


def _extract_batch(conn, runtime, cancel, counts: Counter, sid: int, batch: list[Turn],
                   budget: tuple[int, int]) -> None:
    through = batch[-1].id
    drop = lambda reason, item: _log(conn, "extract.drop", {  # noqa: E731
        "session_id": sid, "through_turn_id": through, "reason": reason, "item": item})
    try:
        cands = extract_candidates(runtime, batch, known_labels(conn), cancel=cancel, on_drop=drop,
                                   max_turn_tokens=budget[0], n_ctx=budget[1],
                                   context=_context(conn, sid, batch))
    except Cancelled:
        raise
    except Exception as e:  # poison batch: record it and move past rather than retry forever
        if _transient(e):
            raise
        detail = _err(e)
        counts["skipped"] += 1
        _log(conn, "consolidate.skip", {"session_id": sid, "through_turn_id": through, "error": detail})
        with transaction(conn):
            conn.execute("INSERT INTO consolidation_candidates(session_id, through_turn_id, candidate_json,"
                         " status, detail) VALUES (?,?,'{}','skipped',?)", (sid, through, detail))
        _set_pointer(conn, sid, through)
        return
    if not cands:
        _set_pointer(conn, sid, through)
        return
    with transaction(conn):
        conn.executemany("INSERT INTO consolidation_candidates(session_id, through_turn_id, candidate_json)"
                         " VALUES (?,?,?)", [(sid, through, json.dumps(asdict(c))) for c in cands])
    _process_pending(conn, runtime, cancel, counts, sid)


def _run_session(conn, runtime, cancel, counts: Counter, sid: int, budget: tuple[int, int]) -> None:
    _process_pending(conn, runtime, cancel, counts, sid)  # resume first; never re-extract
    for batch in _batches(turns_after(conn, sid, _pointer(conn, sid))):
        if cancel.is_set():
            raise Cancelled()
        _extract_batch(conn, runtime, cancel, counts, sid, batch, budget)


def _run_session_guarded(conn, runtime, cancel, counts: Counter, sid: int, budget: tuple[int, int]) -> None:
    """Errors are handled per batch; this catches the rest so one session never stops the run.
    Cancelled and transient errors end the run with the pointer where it is."""
    try:
        _run_session(conn, runtime, cancel, counts, sid, budget)
    except Cancelled:
        raise
    except Exception as e:
        if _transient(e):
            raise
        log.exception("consolidation of session %s failed", sid)
        _log(conn, "consolidate.session_error", {"session_id": sid, "error": _err(e)})


def run_consolidation(db_path: Path, runtime, gate: RuntimeGate, settings: Settings) -> RunSummary:
    """Backup, then consolidate every session with unconsolidated work, then rebuild the profile.
    A suggestion (user-owned fact) counts under `suggestions` only, not under updated/retired."""
    if not has_work(db_path):
        return RunSummary()
    backup(db_path, settings.data_dir / "backups", settings.backups_keep)
    conn = connect(db_path)
    counts: Counter = Counter()
    cancelled, error = False, None
    budget = (settings.extract_max_turn_tokens, settings.n_ctx)
    try:
        with gate.background() as cancel:
            try:
                for (sid,) in conn.execute("SELECT id FROM sessions ORDER BY id").fetchall():
                    if _session_has_work(conn, sid):
                        counts["sessions"] += 1
                        _run_session_guarded(conn, runtime, cancel, counts, sid, budget)
                build_profile(conn, runtime.count_tokens, settings.profile_token_budget)
            except Cancelled:
                cancelled = True
            except Exception as e:  # transient: retried by the next idle run; nothing was skipped
                if not _transient(e):
                    raise
                error = _err(e)
                log.warning("consolidation stopped on a transient error: %s", error)
                try:
                    _log(conn, "consolidate.transient", {"error": error})
                except sqlite3.OperationalError:  # the DB may be the thing that is locked
                    pass
    finally:
        conn.close()
    return RunSummary(cancelled=cancelled, error=error, **counts)
