"""Candidate extraction: the local model decides which facts matter and labels them freely."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from lihme.canonical import (
    canonicalize_attribute,
    canonicalize_entity,
    content_words,
    normalize_fact_value,
    normalize_label,
    split_entity,
    topic_path,
)
from lihme.config import DEFAULT_EXTRACT_MAX_TURN_TOKENS
from lihme.consolidate.chunking import MAX_TURN_CHUNKS, split_turn, views  # noqa: F401 (re-exported)
from lihme.consolidate.gate import is_noise_turn
from lihme.consolidate.people import attach_names
from lihme.runtime.base import ChatMessage, ModelRuntime
from lihme.store.models import Turn

log = logging.getLogger(__name__)

MAX_TOKENS = 768
TEMPLATE_MARGIN = 32  # chat-template tokens around the system and user messages
MIN_TURN_TOKENS = 64
CONTEXT_TURN_TOKENS = 300  # each read-only context turn is clipped to its last ~300 tokens
CONTEXT_HEADER = "Context (do not extract from it):"

CANDIDATE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "attribute": {"type": "string"},
                    "value": {"type": "string"},
                    "statement": {"type": "string"},
                    "importance": {"type": "number"},
                    "valid_from": {"type": ["string", "null"]},
                    "source_turn_index": {"type": "integer"},
                    "ended": {"type": "boolean"},
                },
                "required": ["entity", "attribute", "value", "statement", "importance",
                             "valid_from", "source_turn_index"],
            },
        }
    },
    "required": ["facts"],
}

SYSTEM_PROMPT = """\
You read a user's chat message and pick out the facts worth remembering about them.
You decide what is important. Keep durable facts that would still matter in a later conversation; skip moods, weather, passing remarks, questions and anything the assistant said.
Lines under "Context (do not extract from it)" are the turns just before the message, there only so you understand it. Take facts from the numbered message only.
Each fact has:
- entity: "user" for the speaker. Another person or a pet is never "user": its entity is relation:name, in lowercase, its relation to the user plus its first name, and its name, job or age are facts of that entity. "my aunt Rosa" gives entity "aunt:rosa", attribute "name", value "Rosa". Use the bare relation ("aunt") only when neither the message nor the context gives the name.
- attribute: a short snake_case label. Reuse a label from "Labels already used" when it means the same thing, otherwise coin one.
- value: the bare value, ONE thing, in the user's words. "A, B and C" gives three facts with one value each, never one combined value.
- statement: one short third-person sentence stating the fact.
- importance: 0 to 1, how much the fact matters for knowing this person.
- valid_from: the ISO date (YYYY-MM-DD) the fact became true, worked out from "Today is", else null.
- source_turn_index: the number in brackets.
- ended: true only when the user says the fact stopped being true ("I don't do X anymore", "I left X"); the value is then the thing that ended. Leave it out otherwise.
Never guess and never write placeholders. Small talk gives an empty list.

Today is 2026-05-10.
Labels already used: entities: user; attributes: workplace, home_city
[1] I'm 34, a nurse at Fairview Clinic, and I can't eat shellfish.
{"facts":[{"entity":"user","attribute":"age","value":"34","statement":"The user is 34 years old.","importance":0.6,"valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"job","value":"nurse","statement":"The user works as a nurse.","importance":0.8,"valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"workplace","value":"Fairview Clinic","statement":"The user works at Fairview Clinic.","importance":0.7,"valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"food_allergy","value":"shellfish","statement":"The user is allergic to shellfish.","importance":0.9,"valid_from":null,"source_turn_index":1}]}

Today is 2026-05-10.
Labels already used: entities: user; attributes: age, job
[1] My brother Teo moved to Halden two weeks ago. I like knitting, chess and the cello.
{"facts":[{"entity":"brother:teo","attribute":"name","value":"Teo","statement":"The user's brother is Teo.","importance":0.6,"valid_from":null,"source_turn_index":1},{"entity":"brother:teo","attribute":"home_city","value":"Halden","statement":"The user's brother Teo lives in Halden.","importance":0.4,"valid_from":"2026-04-26","source_turn_index":1},{"entity":"user","attribute":"hobby","value":"knitting","statement":"The user likes knitting.","importance":0.5,"valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"hobby","value":"chess","statement":"The user plays chess.","importance":0.5,"valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"hobby","value":"cello","statement":"The user plays the cello.","importance":0.5,"valid_from":null,"source_turn_index":1}]}

Today is 2026-05-10.
Labels already used: entities: user, cousin:ines; attributes: club, name
Context (do not extract from it):
user: My cousin Ines is staying with us this week.
assistant: How nice! What does she do?
[1] She's a pilot. Sadly I'm not in the rowing club anymore.
{"facts":[{"entity":"cousin:ines","attribute":"job","value":"pilot","statement":"The user's cousin Ines is a pilot.","importance":0.4,"valid_from":null,"source_turn_index":1},{"entity":"user","attribute":"club","value":"rowing club","statement":"The user is no longer in the rowing club.","importance":0.5,"valid_from":null,"source_turn_index":1,"ended":true}]}

Today is 2026-05-10.
Labels already used: entities: user, brother:teo; attributes: hobby, name
[1] We adopted a beagle called Pip yesterday!
{"facts":[{"entity":"dog:pip","attribute":"name","value":"Pip","statement":"The user's dog, a beagle, is called Pip.","importance":0.6,"valid_from":"2026-05-09","source_turn_index":1}]}

Today is 2026-05-10.
Labels already used: entities: user; attributes: hobby
[1] Ha, slow afternoon. How do magnets work anyway?
{"facts":[]}"""

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_PURE_NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")
_PLACEHOLDERS = frozenset({"unknown", "null", "n_a", "none"})


@dataclass(frozen=True)
class KnownLabels:
    """The store's most used active-fact labels, offered to the model for reuse."""
    entities: tuple[str, ...] = ()
    attributes: tuple[str, ...] = ()

    def line(self) -> str:
        if not (self.entities or self.attributes):
            return "Labels already used: none"
        return (f"Labels already used: entities: {', '.join(self.entities)}; "
                f"attributes: {', '.join(self.attributes)}")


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
    ended: bool = False  # the user said this stopped being true: never added, only retires a match


def _sendable(turn: Turn) -> bool:
    return (
        turn.role == "user"
        and not turn.redacted
        and turn.content.strip() != "[removed]"
        and not is_noise_turn(turn.content)
    )


def _context_ok(turn: Turn) -> bool:
    return not turn.redacted and turn.content.strip() not in ("", "[removed]")


def context_lines(context: Sequence[Turn], count_tokens: Callable[[str], int]) -> list[str]:
    """The read-only context block: each usable turn flattened and clipped to its last tokens."""
    usable = [t for t in context if _context_ok(t)]
    clip = lambda text: split_turn(" ".join(text.split()), count_tokens, CONTEXT_TURN_TOKENS)[-1]  # noqa: E731
    return [CONTEXT_HEADER, *(f"{t.role}: {clip(t.content)}" for t in usable)] if usable else []


@dataclass(frozen=True)
class _Ground:
    """Extra grounding text: the previous user turn may ground a value; any context turn may ground
    a person's name in an entity key. Assistant text alone never grounds a value."""
    user: str = ""
    any: str = ""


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


def _value_type(norm: str) -> str:
    if _iso_date(norm) == norm:
        return "date"
    return "number" if _PURE_NUMBER.fullmatch(norm) else "text"


def _whole(token: str, text: str) -> bool:
    return re.search(rf"(?<![\w.]){re.escape(token)}(?!\w|\.\d)", text, re.I) is not None


def _grounded(value: str, text: str) -> bool:
    """Every number must appear as a whole number; else one content word must appear as a
    whole word; else (a short value such as "go") the whole value must appear as a word."""
    nums = _NUMBER.findall(value)
    if nums:
        return all(_whole(n, text) for n in nums)
    words = content_words(value)
    if words:
        return bool(words & content_words(text))
    return _whole(value.strip(), text)


_topic_path = topic_path  # kept for callers that import it from here


def _importance(v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("bad importance")
    return min(1.0, max(0.0, float(v)))


def _entity(raw: str, text: str) -> str:
    """Canonical entity; a person key whose name is not in the turn or its context falls back to the relation."""
    entity = canonicalize_entity(raw)
    rel, name = split_entity(entity)
    return rel if name is not None and not _grounded(name.replace("_", " "), text) else entity


def _parse_item(item: object, turn_ids: Sequence[int], texts: Sequence[str], ground: _Ground) -> Candidate:
    """Validate one raw item against general guards only; no label is ever rejected for its name."""
    if not isinstance(item, dict):
        raise ValueError("not an object")
    for key in ("entity", "attribute", "value", "statement"):
        if not _nonempty(item.get(key)):
            raise ValueError(f"bad {key}")
    idx = item.get("source_turn_index")
    if isinstance(idx, bool) or not isinstance(idx, int) or not 1 <= idx <= len(turn_ids):
        raise ValueError("bad source_turn_index")
    target = texts[idx - 1]
    entity = _entity(item["entity"], f"{target}\n{ground.any}")
    attribute = canonicalize_attribute(item["attribute"])
    if not entity or not attribute:
        raise ValueError("label has no letters")
    raw = item["value"].strip()
    if normalize_label(raw) in _PLACEHOLDERS:
        raise ValueError("placeholder value")
    norm = normalize_fact_value(raw, None, attribute)
    if not norm:
        raise ValueError("value has no letters or digits")
    vtype = _value_type(norm)
    if vtype != "date" and not (_grounded(raw, target) or _grounded(raw, ground.user)):
        raise ValueError("value not grounded in source turn")
    return Candidate(
        entity=entity,
        attribute=attribute,
        value=norm,
        value_type=vtype,
        statement=item["statement"].strip(),
        topic_path=_topic_path(entity, attribute),
        valid_from=_iso_date(item.get("valid_from")),
        importance=_importance(item.get("importance")),
        source_turn_ids=(turn_ids[idx - 1],),
        ended=item.get("ended") is True,
    )


def _dedupe(cands: Sequence[Candidate]) -> list[Candidate]:
    merged: dict[tuple[str, str, str, bool], Candidate] = {}
    for c in cands:
        key = (c.entity, c.attribute, c.value, c.ended)
        prev = merged.get(key)
        if prev is None:
            merged[key] = c
            continue
        best = c if c.importance > prev.importance else prev
        ids = tuple(sorted({*prev.source_turn_ids, *c.source_turn_ids}))
        merged[key] = Candidate(**{**best.__dict__, "source_turn_ids": ids})
    return list(merged.values())


def _extract_once(runtime, sent: Sequence[Turn], header: list[str], ground: _Ground, cancel,
                  on_drop) -> list[Candidate]:
    lines = [*header, *(f"[{i}] {t.content.strip()}" for i, t in enumerate(sent, 1))]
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
            out.append(_parse_item(item, ids, [t.content for t in sent], ground))
        except ValueError as exc:
            log.warning("extract: dropped invalid item (%s): %r", exc, item)
            if on_drop is not None:
                on_drop(str(exc), item)
    return attach_names(out)


def turn_budget(count_tokens: Callable[[str], int], header: Sequence[str], max_turn_tokens: int,
                n_ctx: int | None) -> int:
    """The setting, capped so system prompt + header + turn + reply fit n_ctx (None: no cap)."""
    if n_ctx is None:
        return max_turn_tokens
    overhead = count_tokens(SYSTEM_PROMPT) + count_tokens(" ".join(header)) + TEMPLATE_MARGIN
    return min(max_turn_tokens, max(MIN_TURN_TOKENS, n_ctx - overhead - MAX_TOKENS))


def extract_candidates(
    runtime: ModelRuntime,
    turns: Sequence[Turn],
    known_labels: KnownLabels = KnownLabels(),
    *,
    cancel: threading.Event | None = None,
    on_drop: Callable[[str, object], None] | None = None,
    max_turn_tokens: int = DEFAULT_EXTRACT_MAX_TURN_TOKENS,
    n_ctx: int | None = None,
    context: Sequence[Turn] = (),
) -> list[Candidate]:
    """`on_drop(reason, item)` is called for every candidate the guards reject and for a truncated turn.
    A turn over the budget (`max_turn_tokens`, capped by `n_ctx`) is extracted chunk by chunk.
    `context` (the previous user and assistant turns) is sent read-only and never extracted from."""
    sent = [t for t in turns if _sendable(t)]
    if not sent:
        return []
    today = _iso_date(turns[-1].created_at) or date.today().isoformat()
    usable = [t for t in context if _context_ok(t)]
    header = [f"Today is {today}.", known_labels.line(), *context_lines(usable, runtime.count_tokens)]
    ground = _Ground(user="\n".join(t.content for t in usable if t.role == "user"),
                     any="\n".join(t.content for t in usable))
    budget = turn_budget(runtime.count_tokens, header, max_turn_tokens, n_ctx)
    calls = views(sent, runtime.count_tokens, budget, on_drop)
    return _dedupe([c for view in calls for c in _extract_once(runtime, view, header, ground, cancel, on_drop)])
