"""Build the frozen profile block from active facts, in priority order."""

from collections.abc import Callable

from lihme.canonical import FAMILY_ENTITIES
from lihme.store.facts import list_facts
from lihme.store.models import ProfileVersion
from lihme.store.profile import get_profile, latest_profile, save_profile_version

_IDENTITY = {"name", "nickname", "age", "birthday", "birth_date", "hometown",
             "city", "location", "language", "languages"}
_PAGE = 500
_WORK = {"profession", "company", "university", "school", "degree", "year", "cgpa", "gpa"}


def _class(f) -> int:
    if f.attribute in _IDENTITY:
        return 0
    if f.attribute in _WORK:
        return 1
    if f.entity in FAMILY_ENTITIES:
        return 2
    if f.attribute.startswith("favorite_") or "preference" in f.attribute:
        return 3
    return 4


def _all_active(conn) -> list:
    out, offset = [], 0
    while True:
        page = list_facts(conn, limit=_PAGE, offset=offset)
        out.extend(page)
        if len(page) < _PAGE:
            return out
        offset += _PAGE


def build_profile(conn, count_tokens: Callable[[str], int], budget: int) -> ProfileVersion | None:
    facts = _all_active(conn)
    # two stable sorts: recency desc (None last), then class asc / importance desc
    facts.sort(key=lambda f: f.last_recalled_at or "", reverse=True)
    facts.sort(key=lambda f: (_class(f), -f.importance))
    lines, ids = [], []
    for f in facts:
        line = f"- {f.statement}"
        if count_tokens("\n".join([*lines, line])) > budget:
            break
        lines.append(line)
        ids.append(f.id)
    text = "\n".join(lines)
    latest = latest_profile(conn)
    if text == (latest.text if latest else ""):
        return None
    return get_profile(conn, save_profile_version(conn, text, count_tokens(text), ids))
