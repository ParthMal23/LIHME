"""Cut an over-long turn into chunks that fit the extraction budget."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import replace

from lihme.store.models import Turn

log = logging.getLogger(__name__)

MAX_TURN_CHUNKS = 4  # a longer turn is truncated after this many chunks


def _cut(text: str, count_tokens: Callable[[str], int], budget: int) -> list[str]:
    """Cut by words, or by characters when there are no spaces (CJK, pasted blobs), until each fits."""
    n = count_tokens(text)
    if n <= budget or len(text) <= 1:
        return [text]
    k = max(2, math.ceil(n / budget))
    words = text.split()
    if len(words) > 1:
        step = math.ceil(len(words) / k)
        parts = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
    else:
        step = math.ceil(len(text) / k)
        parts = [text[i:i + step] for i in range(0, len(text), step)]
    return [p for part in parts for p in _cut(part, count_tokens, budget)]


def split_turn(text: str, count_tokens: Callable[[str], int], budget: int) -> list[str]:
    """Pack paragraphs into chunks of at most budget tokens; an over-long paragraph is cut first."""
    pieces = [p for para in re.split(r"\n\s*\n", text.strip()) for p in _cut(para, count_tokens, budget)]
    chunks: list[str] = []
    for piece in pieces:
        merged = f"{chunks[-1]}\n\n{piece}" if chunks else ""
        chunks = [*chunks[:-1], merged] if merged and count_tokens(merged) <= budget else [*chunks, piece]
    return chunks


def views(sent: Sequence[Turn], count_tokens, budget: int, on_drop) -> list[list[Turn]]:
    """One call for the batch, or, when a turn is over budget, one call per chunk of each turn."""
    if all(count_tokens(t.content) <= budget for t in sent):
        return [list(sent)]
    views: list[list[Turn]] = []
    for t in sent:
        chunks = split_turn(t.content, count_tokens, budget)
        if len(chunks) > MAX_TURN_CHUNKS:
            item = {"turn_id": t.id, "chunks": len(chunks), "kept": MAX_TURN_CHUNKS}
            log.warning("extract: turn truncated %r", item)
            if on_drop is not None:
                on_drop("turn truncated", item)
        views = [*views, *([replace(t, content=c)] for c in chunks[:MAX_TURN_CHUNKS])]
    return views
