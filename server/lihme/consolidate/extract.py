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
    canonicalize_value_type,
    normalize_fact_value,
)
from lihme.consolidate.gate import is_noise_turn
from lihme.runtime.base import ChatMessage, ModelRuntime
from lihme.store.models import Turn

log = logging.getLogger(__name__)

MAX_TOKENS = 768

_STR = {"type": "string"}
CANDIDATE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity": _STR,
                    "attribute": _STR,
                    "value": _STR,
                    "value_type": _STR,
                    "statement": _STR,
                    "topic_path": {"type": "array", "items": _STR, "minItems": 1, "maxItems": 3},
                    "valid_from": {"type": ["string", "null"]},
                    "importance": {"type": "number", "minimum": 0, "maximum": 1},
                    "source_turn_index": {"type": "integer"},
                },
                "required": [
                    "entity", "attribute", "value", "statement",
                    "topic_path", "importance", "source_turn_index",
                ],
            },
        }
    },
    "required": ["facts"],
}

SYSTEM_PROMPT = """\
You extract memory facts from a user's chat messages.
Extract only stable, durable facts about the user and about the people, places and things in their life.
Skip opinions about the conversation, transient states (for example "I'm tired today") and anything the assistant said.
Rules:
- entity: the literal word "user" for the speaker, even when the speaker gives their own name. Facts about another person use ONE relationship word as entity ("mother", "father", "sister", "brother", "friend"), never "user". A relative's name is a fact with that relationship word as entity, attribute "name": the mother Dina Roy gives entity "mother", attribute "name", value "Dina Roy". Their job is attribute "profession", their age is "age".
- The speaker's own name is a fact: entity "user", attribute "name", value the full name (first and last).
- city means where the user (or the entity) lives now. Never use city for where a university, company or other institution is located.
- attribute "name" is ONLY a person's proper name (never a phrase, role or year of study). Facts about a relative, such as their age, use the relationship word as entity, never "user". Never output placeholder values such as "unknown": leave the fact out instead.
- Weather, small talk and places mentioned in passing are not facts: a place is a fact only when the user lives, studies, works or travelled there by choice. A place the user went to is attribute "visited_place", one fact per place. Use "company" for where the user works or interns, "university" for where they study.
- Dates in value, such as birth_date, must be YYYY-MM-DD.
- attribute: lowercase snake_case. Prefer these names: name, age, birth_date, city, hometown, university, degree, year, cgpa, profession, company, project, programming_languages, hobby, allergy, diet, favorite_food, favorite_movie, favorite_music, favorite_sport, routine, travel_mode, visited_place.
- value: short, one value per fact. List several values as several facts.
- Resolve relative dates ("last month", "next year") to ISO dates (YYYY-MM-DD) using the "Today is" line. Put the date in valid_from when the fact started then; otherwise use null.
- statement: one short third-person sentence. Refer to the user by name if the messages state it, otherwise as "The user".
- topic_path: 1 to 3 short topic labels, broad to narrow, for example ["Education", "University"].
- importance: 0 to 1. Use 0.9 for name and birth date, 0.8 for city, university, profession and company, 0.6 for degree, year and grades, 0.4 or less for minor details. Do not give every fact 1.0.
- source_turn_index: the number in brackets of the message that states the fact.
Keep every field terse: statements under 10 words, no value_type unless needed. Each fact appears once, taken from the one message that states it. Return at most 7 facts, most important first.
Return an empty facts list when there is nothing to extract.

Example input:
[1] My dad Omar is 52 and a pilot. I'm 30, and I use Go and Zig, and I'm building a project called Skyboard.
Example output:
{"facts":[{"entity":"father","attribute":"name","value":"Omar","statement":"The user's father is Omar.","topic_path":["Family"],"importance":0.5,"source_turn_index":1},{"entity":"father","attribute":"age","value":"52","statement":"Omar is 52.","topic_path":["Family"],"importance":0.4,"source_turn_index":1},{"entity":"father","attribute":"profession","value":"pilot","statement":"Omar is a pilot.","topic_path":["Family"],"importance":0.4,"source_turn_index":1},{"entity":"user","attribute":"age","value":"30","statement":"The user is 30.","topic_path":["Identity"],"importance":0.7,"source_turn_index":1},{"entity":"user","attribute":"programming_languages","value":"Go","statement":"The user uses Go.","topic_path":["Skills"],"importance":0.5,"source_turn_index":1},{"entity":"user","attribute":"programming_languages","value":"Zig","statement":"The user uses Zig.","topic_path":["Skills"],"importance":0.5,"source_turn_index":1},{"entity":"user","attribute":"project","value":"Skyboard","statement":"The user is building Skyboard.","topic_path":["Projects"],"importance":0.5,"source_turn_index":1}]}

Example input:
[1] Hi, I'm Jane Doe. My brother Sam is 19 and studies law. I'm allergic to shellfish.
Example output:
{"facts":[{"entity":"user","attribute":"name","value":"Jane Doe","statement":"The user's name is Jane Doe.","topic_path":["Identity"],"importance":0.9,"source_turn_index":1},{"entity":"brother","attribute":"name","value":"Sam","statement":"Jane's brother is Sam.","topic_path":["Family"],"importance":0.5,"source_turn_index":1},{"entity":"brother","attribute":"age","value":"19","statement":"Sam is 19.","topic_path":["Family"],"importance":0.4,"source_turn_index":1},{"entity":"user","attribute":"allergy","value":"shellfish","statement":"Jane is allergic to shellfish.","topic_path":["Health"],"importance":0.7,"source_turn_index":1}]}"""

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
    vtype = str(item.get("value_type") or "").strip().lower()
    if vtype == "date" or str(item["attribute"]).strip().lower().endswith("_date"):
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
    """Validate and canonicalise one raw item; raise ValueError describing the first problem."""
    if not isinstance(item, dict):
        raise ValueError("not an object")
    for key in ("entity", "attribute", "value", "statement"):
        if not _nonempty(item.get(key)):
            raise ValueError(f"bad {key}")
    topics = item.get("topic_path")
    if not (isinstance(topics, list) and 1 <= len(topics) <= 3 and all(_nonempty(t) for t in topics)):
        raise ValueError("bad topic_path")
    imp = item.get("importance")
    if isinstance(imp, bool) or not isinstance(imp, (int, float)):
        raise ValueError("bad importance")
    idx = item.get("source_turn_index")
    if isinstance(idx, bool) or not isinstance(idx, int) or not 1 <= idx <= len(turn_ids):
        raise ValueError("bad source_turn_index")
    vtype = item.get("value_type")
    idx = _grounded_index(item, idx, texts)
    _check_self_name(item, texts[idx - 1])
    _check_travel(item, texts[idx - 1])
    return Candidate(
        entity=canonicalize_entity(item["entity"]),
        attribute=canonicalize_attribute(item["attribute"]),
        value=normalize_fact_value(item["value"], item.get("value_type"), canonicalize_attribute(item["attribute"])),
        value_type=canonicalize_value_type(vtype) if _nonempty(vtype) else "text",
        statement=item["statement"].strip(),
        topic_path=tuple(t.strip() for t in topics),
        valid_from=_iso_date(item.get("valid_from")),
        importance=min(1.0, max(0.0, float(imp))),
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
    if prior_summary.strip():
        lines.append(f"Known so far: {prior_summary.strip()}")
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
