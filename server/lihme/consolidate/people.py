"""People identity: `relation:name` entity keys, relation-only attachment, and the user's-own-name guard."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from lihme.canonical import person_entity, split_entity, topic_path

if TYPE_CHECKING:
    from lihme.consolidate.extract import Candidate

# General first-person naming phrases, as word sequences; the name must be the very next word.
_NAMING = (("my", "name", "is"), ("my", "name's"), ("i'm",), ("i", "am"), ("call", "me"), ("i", "go", "by"))
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def _with_entity(c: Candidate, entity: str) -> Candidate:
    return c if entity == c.entity else replace(c, entity=entity, topic_path=topic_path(entity, c.attribute))


def attach_names(cands: Sequence[Candidate]) -> list[Candidate]:
    """Within one extraction: a bare relation's `name` fact becomes that person's key, and the other
    bare-relation facts attach to the person when the call names exactly one person with that relation."""
    named = [_with_entity(c, person_entity(c.entity, c.value))
             if c.attribute == "name" and split_entity(c.entity)[1] is None and c.entity != "user" else c
             for c in cands]
    people: dict[str, set[str]] = {}
    for c in named:
        rel, name = split_entity(c.entity)
        if name is not None:
            people = {**people, rel: people.get(rel, set()) | {c.entity}}
    return [_with_entity(c, next(iter(people[c.entity])))
            if c.entity != "user" and len(people.get(c.entity, ())) == 1 else c for c in named]


def attach_person(conn, cand: Candidate) -> Candidate:
    """A relation-only fact attaches to the single active person with that relation, if exactly one exists."""
    rel, name = split_entity(cand.entity)
    if name is not None or rel == "user":
        return cand
    prefix = f"{rel}:"
    rows = conn.execute("SELECT DISTINCT entity FROM facts WHERE status='active' "
                        "AND substr(entity, 1, ?) = ?", (len(prefix), prefix)).fetchall()
    return _with_entity(cand, rows[0][0]) if len(rows) == 1 else cand


def names_self(text: str, value: str) -> bool:
    """True when `text` has a first-person naming phrase whose next word is the value's first word."""
    words = _TOKEN.findall((text or "").replace("’", "'").casefold())
    first = (value or "").casefold().replace("_", " ").split()
    if not first:
        return False
    for i in range(len(words)):
        for phrase in _NAMING:
            j = i + len(phrase)
            if tuple(words[i:j]) == phrase and j < len(words) and words[j] == first[0]:
                return True
    return False
