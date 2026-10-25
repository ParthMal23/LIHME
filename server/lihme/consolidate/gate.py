"""Rule-based turn gate: drop only pure-noise user turns before LLM extraction.

Conservative by design: when in doubt the turn is kept, because extraction plus
reconcile NOOP is the real filter and a missed fact costs more than an LLM call.
Ported from v1 gate.py (rule lists only; the LLM path is dropped).
"""

import re

_FLAGS = re.IGNORECASE

# v1 HIGH_VALUE/STABLE_FACT patterns all begin with a first-person word, so
# PERSONAL_MARKER subsumes them; only remember-intent needs its own list.
_REMEMBER_INTENT = re.compile(
    "|".join(
        [
            r"\bremember\b",
            r"\bkeep this in mind\b",
            r"\bdon'?t forget\b",
            r"\bstore (?:this|that|it|into|in)\b",
            r"\bupdate (?:this|that|it)\b",
            r"\bnote (?:this|that|it) down\b",
            r"\bsave (?:this|that|it)\b",
        ]
    ),
    _FLAGS,
)

# First-person words (apostrophes are normalized to straight before matching).
_PERSONAL_MARKER = re.compile(
    r"\b(?:i|i'(?:m|ve|d|ll)|im|my|me|mine|we|our)\b", _FLAGS
)

_QUESTION_PREFIX = re.compile(
    r"^(?:what|why|how|when|where|who|which|can you|could you|will you|would you|do you|did you|is|are)\b",
    _FLAGS,
)

# One or more greeting/thanks/ack phrases; whatever follows is the tail.
_GREETING_LEAD = re.compile(
    r"^(?:(?:hi|hello|hey|thanks|thank you|thx|ty|ok|okay|cool|great|nice|awesome|bye|goodbye"
    r"|lol|haha|yeah|yep|yes|sure|alright|got it|will do|sounds good|cheers"
    r"|good (?:morning|afternoon|evening|night))\b[^\w']*)+",
    _FLAGS,
)
# A tail of <= 3 words is noise only if every word is filler; else it may carry a fact.
_FILLER = frozenset(
    "so much a lot you again for now the help chat all everyone there man bro guys buddy"
    " very really that that's it this".split()
)
_WORD = re.compile(r"[\w']+")
_QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})

_WS = re.compile(r"\s+")
_SENTENCE_BREAK = re.compile(r"[.!?]\s+\S")


def is_noise_turn(text: str) -> bool:
    t = _WS.sub(" ", text.strip().translate(_QUOTES))
    if not t:
        return True
    if _REMEMBER_INTENT.search(t) or _PERSONAL_MARKER.search(t):
        return False
    lead = _GREETING_LEAD.match(t)
    if lead:
        tail = _WORD.findall(t[lead.end():].lower())
        return len(tail) <= 3 and all(w in _FILLER for w in tail)
    if _SENTENCE_BREAK.search(t):  # a statement precedes/follows: not a pure question
        return False
    return t.endswith("?") or bool(_QUESTION_PREFIX.match(t))
