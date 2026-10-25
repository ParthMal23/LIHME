"""Build the frozen profile block from active facts, most important first (the model's judgement)."""

from collections.abc import Callable

from lihme.store.facts import list_facts
from lihme.store.models import ProfileVersion
from lihme.store.profile import get_profile, latest_profile, save_profile_version

_PAGE = 500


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
    # stable sorts, last key first: importance desc, then recency desc (None last), then id
    facts.sort(key=lambda f: f.id)
    facts.sort(key=lambda f: f.last_recalled_at or "", reverse=True)
    facts.sort(key=lambda f: -f.importance)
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
