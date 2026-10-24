"""Safe FTS5 query building: every token is quoted, user text never reaches MATCH raw."""

import re

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "the a an is are was what my i me do does did of to in on for and how where when who "
    "which now".split())
PAST_ONLY_STOPWORDS = frozenset({"before"})


def build_fts_query(text: str, *, past: bool) -> str | None:
    drop = STOPWORDS | PAST_ONLY_STOPWORDS if past else STOPWORDS
    seen: dict[str, None] = {}
    for tok in _TOKEN.findall(text.lower()):
        if len(tok) >= 2 and tok not in drop:
            seen.setdefault(tok)
    return " OR ".join(f'"{t}"' for t in seen) or None
