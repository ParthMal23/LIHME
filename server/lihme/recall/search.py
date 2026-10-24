"""Hybrid recall: FTS5 BM25 plus vector KNN, fused with reciprocal rank fusion."""

import logging
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass

import sqlite_vec

from lihme.recall.fts import build_fts_query
from lihme.recall.synonyms import expand_query
from lihme.store.facts import get_fact, mark_recalled
from lihme.store.models import Fact, Turn
from lihme.store.turns import get_turn

log = logging.getLogger(__name__)

RRF_K = 60
OVERFETCH = 30
_PAST = re.compile(r"\b(used to|before|previously|earlier|old|former|was my|did i)\b", re.I)


@dataclass(frozen=True)
class RecalledFact:
    fact: Fact
    score: float


@dataclass(frozen=True)
class RecalledTurn:
    turn: Turn
    score: float


@dataclass(frozen=True)
class RecallResult:
    facts: tuple[RecalledFact, ...]
    turns: tuple[RecalledTurn, ...]
    took_ms: float


def is_past_query(text: str) -> bool:
    return bool(_PAST.search(text))


def _fuse(*rankings: list[int]) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, rid in enumerate(ranking, start=1):
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _bm25_ids(conn, table: str, match: str | None) -> list[int]:
    if match is None:
        return []
    rows = conn.execute(
        f"SELECT rowid FROM {table} WHERE {table} MATCH ? ORDER BY bm25({table}) LIMIT ?",
        (match, OVERFETCH)).fetchall()
    return [r[0] for r in rows]


def _vec_ids(conn, table: str, id_col: str, blob: bytes) -> list[int]:
    rows = conn.execute(
        f"SELECT {id_col} FROM {table} WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        (blob, OVERFETCH)).fetchall()
    return [r[0] for r in rows]


def recall(conn, query: str, *, embed_query: Callable[[str], list[float]],
           count_tokens: Callable[[str], int], max_facts: int, max_turns: int,
           token_budget: int, exclude_session_id: int | None) -> RecallResult:
    blob = sqlite_vec.serialize_float32(embed_query(query))
    t0 = time.perf_counter()
    past = is_past_query(query)
    match = build_fts_query(expand_query(query), past=past)
    allowed = ("active", "retired") if past else ("active",)

    facts: list[RecalledFact] = []
    for fid, score in _fuse(_bm25_ids(conn, "facts_fts", match),
                            _vec_ids(conn, "fact_vec", "fact_id", blob)):
        if len(facts) >= max_facts:
            break
        fact = get_fact(conn, fid)
        if fact.status in allowed:
            facts.append(RecalledFact(fact, score))

    turns: list[RecalledTurn] = []
    for tid, score in _fuse(_bm25_ids(conn, "turns_fts", match),
                            _vec_ids(conn, "turn_vec", "turn_id", blob)):
        if len(turns) >= max_turns:
            break
        try:
            turn = get_turn(conn, tid)
        except KeyError:
            continue
        if not turn.redacted and turn.session_id != exclude_session_id:
            turns.append(RecalledTurn(turn, score))

    kept_f, kept_t, used = [], [], 0
    for item, text in [(f, f.fact.statement) for f in facts] + [(t, t.turn.content) for t in turns]:
        used += count_tokens(text)
        if used > token_budget:
            break
        (kept_f if isinstance(item, RecalledFact) else kept_t).append(item)
    took_ms = (time.perf_counter() - t0) * 1000.0

    if kept_f:
        try:
            mark_recalled(conn, [f.fact.id for f in kept_f])
        except sqlite3.OperationalError as exc:
            log.warning("mark_recalled skipped: %s", exc)
    return RecallResult(tuple(kept_f), tuple(kept_t), took_ms)
