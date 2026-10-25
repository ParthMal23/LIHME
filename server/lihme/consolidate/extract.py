"""Candidate extraction: ask the local model for dated fact candidates as constrained JSON."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from lihme.canonical import (
    canonicalize_attribute,
    canonicalize_entity,
    normalize_fact_value,
)
from lihme.consolidate.attributes import ATTRIBUTE_ENUM, ATTRIBUTES, ENTITIES, NUMERIC, describe
from lihme.consolidate.gate import is_noise_turn
from lihme.runtime.base import ChatMessage, ModelRuntime
from lihme.store.models import Turn

log = logging.getLogger(__name__)

MAX_TOKENS = 768

CANDIDATE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "enum": list(ENTITIES)},
                    "attribute": {"type": "string", "enum": list(ATTRIBUTE_ENUM)},
                    "value": {"type": "string"},
                    "valid_from": {"type": ["string", "null"]},
                    "source_turn_index": {"type": "integer"},
                },
                "required": ["entity", "attribute", "value", "valid_from", "source_turn_index"],
            },
        }
    },
    "required": ["facts"],
}

SYSTEM_PROMPT = """\
You extract memory facts from a user's chat messages.
A fact is a stable detail about the user or someone in their life. Skip moods, opinions and anything the assistant said.
entity is "user" for the speaker. For a relative or friend use the relationship word (mother, father, sister, brother, friend, partner, child).
attribute is one of the allowed names. Use "other" only when nothing fits.
value is the bare thing ("cricket", "train"), never a sentence, and holds ONE thing. Several things become several facts.
Weather, temperature and mood are never facts.
A place is a fact only if the user lives, studies, works there, or travelled there by choice.
A job change ("I left X and joined Y") gives only the new company.
Dates are ISO (YYYY-MM-DD), worked out from "Today is". Put the date a fact started in valid_from, else null.
Never guess and never write placeholders. Small talk gives an empty list.
source_turn_index is the number in brackets of the message that states the fact.

Today is 2026-05-10.
[1] I'm 19, doing a diploma in Marine Biology at Lakemont College, second year. I'm vegan.
{"facts":[{"entity":"user","attribute":"age","value":"19","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"degree","value":"diploma in Marine Biology","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"university","value":"Lakemont College","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"year","value":"second year","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"diet","value":"vegan","valid_from":null,"source_turn_index":1}]}

Today is 2026-05-10.
[1] My sister Mira is 15 and my best friend is Tomas. My favorite movie is Harbor Lights. I play squash on weekends. I grew up in Oslo but live in Lyon now.
{"facts":[{"entity":"sister","attribute":"name","value":"Mira","valid_from":null,"source_turn_index":1},{"entity":"sister","attribute":"age","value":"15","valid_from":null,"source_turn_index":1},{"entity":"friend","attribute":"name","value":"Tomas","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"favorite_sport","value":"squash","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"favorite_movie","value":"Harbor Lights","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"hometown","value":"Oslo","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"city","value":"Lyon","valid_from":null,"source_turn_index":1}]}

Today is 2026-05-10.
[1] I left Orbitex last week and joined Maplewood Systems. I code in Ruby and Kotlin, and I take the bus to work every morning.
{"facts":[{"entity":"user","attribute":"company","value":"Maplewood Systems","valid_from":"2026-05-03","source_turn_index":1},{"entity":"user","attribute":"programming_languages","value":"Ruby","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"programming_languages","value":"Kotlin","valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"routine","value":"takes the bus to work every morning","valid_from":null,"source_turn_index":1}]}

Today is 2026-05-10.
[1] Ha, nice weather today, isn't it?
{"facts":[]}"""

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Candidate:
    entity: str
    attribute: str
    value: str
    value_type: str
    statement: str
    topic_path: tuple[str, ...]
    valid_from: str | None
    importance: float
    source_turn_ids: tuple[int, ...]


def _sendable(turn: Turn) -> bool:
    return (
        turn.role == "user"
        and not turn.redacted
        and turn.content.strip() != "[removed]"
        and not is_noise_turn(turn.content)
    )


def _nonempty(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _iso_date(v: object) -> str | None:
    m = _ISO_DATE.match(v.strip()) if isinstance(v, str) else None
    if not m:
        return None
    try:
        return date.fromisoformat(m.group()).isoformat()
    except ValueError:
        return None


_WORD = re.compile(r"[a-z]{3,}")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_SELF_NAME = re.compile(
    r"\b(?:my name is|my name's|i'm|i am|call me|this is|name's)\s+([a-z'-]+(?:\s+[a-z'-]+){0,3})", re.I)


def _contains(value: str, text: str) -> bool:
    words, nums = _WORD.findall(value.lower()), _NUM.findall(value)
    if words:
        return any(w in text.lower() for w in words)
    return bool(nums) and all(re.search(rf"(?<![\d.]){re.escape(n)}(?![\d]|\.\d)", text) for n in nums)


def _grounded_index(item: dict, idx: int, texts: Sequence[str]) -> int:
    """1-based turn index that contains the value: the cited turn first, else any turn in the batch.
    Raises ValueError for a value found nowhere (hallucination guard). Dates are exempt; a number or a
    value with no 3-letter word must appear with the same digits."""
    if str(item["attribute"]).strip().lower().endswith("_date"):
        return idx
    value = item["value"]
    if not _WORD.findall(value.lower()) and not _NUM.findall(value):
        return idx
    for i in [idx, *range(1, len(texts) + 1)]:
        if _contains(value, texts[i - 1]):
            return i
    raise ValueError("value not grounded in source turn")


_TRAVEL = re.compile(r"\b(?:visit|went|go|gone|been|trip|travel|flew|fly|drove|holiday|vacation)", re.I)


def _check_travel(item: dict, text: str) -> None:
    """A visited_place needs a travel word in its source turn (weather and commute chat names places too)."""
    if canonicalize_attribute(item["attribute"]) == "visited_place" and not _TRAVEL.search(text):
        raise ValueError("visited_place without a travel word")


def _check_self_name(item: dict, text: str) -> None:
    """The speaker's own name must follow a first-person naming phrase in the source turn."""
    if canonicalize_entity(item["entity"]) != "user" or canonicalize_attribute(item["attribute"]) != "name":
        return
    words = _WORD.findall(item["value"].lower()) or item["value"].lower().split()
    if not any(w in m.group(1).lower() for m in _SELF_NAME.finditer(text) for w in words):
        raise ValueError("name is not a self-introduction")


def _parse_item(item: object, turn_ids: Sequence[int], texts: Sequence[str]) -> Candidate:
    """Validate one raw item and fill topic, importance, value type and statement from the table."""
    if not isinstance(item, dict):
        raise ValueError("not an object")
    for key in ("entity", "attribute", "value"):
        if not _nonempty(item.get(key)):
            raise ValueError(f"bad {key}")
    entity, attribute = canonicalize_entity(item["entity"]), canonicalize_attribute(item["attribute"])
    if entity not in ENTITIES:
        raise ValueError("unknown entity")
    if attribute not in ATTRIBUTES:
        raise ValueError("unknown attribute")
    idx = item.get("source_turn_index")
    if isinstance(idx, bool) or not isinstance(idx, int) or not 1 <= idx <= len(turn_ids):
        raise ValueError("bad source_turn_index")
    idx = _grounded_index(item, idx, texts)
    if attribute not in NUMERIC and not attribute.endswith("_date") and not re.search(r"[a-z]", item["value"], re.I):
        raise ValueError("text attribute with a numeric value")
    _check_self_name(item, texts[idx - 1])
    _check_travel(item, texts[idx - 1])
    topics, importance, vtype, statement = describe(entity, attribute, item["value"])
    return Candidate(
        entity=entity,
        attribute=attribute,
        value=normalize_fact_value(item["value"], vtype, attribute),
        value_type=vtype,
        statement=statement,
        topic_path=topics,
        valid_from=_iso_date(item.get("valid_from")),
        importance=importance,
        source_turn_ids=(turn_ids[idx - 1],),
    )


def _dedupe(cands: Sequence[Candidate]) -> list[Candidate]:
    merged: dict[tuple[str, str, str], Candidate] = {}
    for c in cands:
        key = (c.entity, c.attribute, c.value)
        prev = merged.get(key)
        if prev is None:
            merged[key] = c
            continue
        best = c if c.importance > prev.importance else prev
        ids = tuple(sorted({*prev.source_turn_ids, *c.source_turn_ids}))
        merged[key] = Candidate(**{**best.__dict__, "source_turn_ids": ids})
    return list(merged.values())


def extract_candidates(
    runtime: ModelRuntime,
    turns: Sequence[Turn],
    prior_summary: str,
    *,
    cancel: threading.Event | None = None,
) -> list[Candidate]:
    sent = [t for t in turns if _sendable(t)]
    if not sent:
        return []
    today = _iso_date(turns[-1].created_at) or date.today().isoformat()
    lines = [f"Today is {today}."]
    lines.extend(f"[{i}] {t.content.strip()}" for i, t in enumerate(sent, 1))
    reply = runtime.complete_json(
        [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", "\n".join(lines))],
        CANDIDATE_SCHEMA,
        max_tokens=MAX_TOKENS,
        cancel=cancel,
    )
    raw = reply.get("facts")
    if not isinstance(raw, list):
        log.warning("extract: 'facts' is not a list; no candidates")
        return []
    ids = [t.id for t in sent]
    out: list[Candidate] = []
    for item in raw:
        try:
            out.append(_parse_item(item, ids, [t.content for t in sent]))
        except ValueError as exc:
            log.warning("extract: dropped invalid item (%s): %r", exc, item)
    return _dedupe(out)
