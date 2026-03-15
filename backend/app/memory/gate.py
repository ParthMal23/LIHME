import json
import logging
import re

import httpx

from app.core.config import CHAT_MODEL, OLLAMA_BASE_URL

logger = logging.getLogger(__name__)

REMEMBER_INTENT_PATTERNS = [
    r"\bremember (this|that|it)\b",
    r"\bkeep this in mind\b",
    r"\bdon'?t forget\b",
    r"\bstore this\b",
    r"\bstore (?:into|in) your memory\b",
    r"\bremember this about me\b",
    r"\bupdate (?:this|that|it|my)\b",
    r"\bplease update\b",
    r"\bnote (?:this|that|it) down\b",
    r"\bsave (?:this|that|it)\b",
]

QUESTION_PREFIXES = (
    "what",
    "why",
    "how",
    "when",
    "where",
    "who",
    "can you",
    "could you",
    "will you",
    "would you",
    "do you",
    "did you",
)

HIGH_VALUE_PATTERNS = [
    r"\bmy (?:name|full name|nickname) is\b",
    r"\bi am \d{1,3}(?: years old)?\b",
    r"\bmy (?:age|birthday|birth date|birthdate|cgpa|gpa) is\b",
    r"\bmy (?:age|birthday|birth date|birthdate|cgpa|gpa) (?:has )?(?:changed|updated) to\b",
    r"\bmy (?:age|birthday|birth date|birthdate|cgpa|gpa) is now\b",
    r"\bmy (?:mother|mom|father|dad|sister|brother|wife|husband|friend|pet)(?:'s)? (?:name|age|birthday|profession|job|work) is\b",
    r"\bmy (?:mother|mom|father|dad|sister|brother|wife|husband|friend|pet) (?:is|works as|works at)\b",
    r"\bi (?:study|studied|work|worked|intern|interned|live|am from|grew up|speak|prefer|like|love|hate)\b",
    r"\bi am allergic to\b",
    r"\bmy favorite\b",
    r"\bmy goal is\b",
    r"\bi want to\b",
    r"\bi dream of\b",
]

STABLE_FACT_PATTERNS = [
    r"\bmy [a-z][a-z'\s_-]{0,40} is\b",
    r"\bmy [a-z][a-z'\s_-]{0,40} is now\b",
    r"\bmy [a-z][a-z'\s_-]{0,40} (?:has )?(?:changed|updated) to\b",
    r"\bmy [a-z][a-z'\s_-]{0,40} name is\b",
    r"\bmy [a-z][a-z'\s_-]{0,40} works as\b",
    r"\bmy [a-z][a-z'\s_-]{0,40} works at\b",
    r"\bi have (?:a|an|my)?\s*[a-z][a-z'\s_-]{0,30}\b",
    r"\bi also have (?:a|an|my)?\s*[a-z][a-z'\s_-]{0,30}\b",
    r"\bi study at\b",
    r"\bi work at\b",
    r"\bi work as\b",
    r"\bi live in\b",
    r"\bi am from\b",
    r"\bi speak\b",
]

BORDERLINE_PATTERNS = [
    r"\bi think\b",
    r"\bi guess\b",
    r"\bi might\b",
    r"\bi plan to\b",
    r"\bi'm planning to\b",
    r"\bi usually\b",
    r"\bi often\b",
]

PERSONAL_MARKERS = [
    "my ",
    "i ",
    "i'm ",
    "i am ",
    "we ",
]

TEMPORARY_MARKERS = [
    "today",
    "tomorrow",
    "right now",
    "for now",
    "this week",
    "tonight",
]


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _looks_like_noise(message: str) -> bool:
    text = _normalize(message)
    if not text:
        return True
    if text.endswith("?") or any(text.startswith(prefix) for prefix in QUESTION_PREFIXES):
        return True
    if len(text.split()) <= 3 and text in {"ok", "okay", "thanks", "thank you", "hi", "hello"}:
        return True
    return False


def _has_remember_intent(message: str) -> bool:
    text = _normalize(message)
    return any(re.search(pattern, text) for pattern in REMEMBER_INTENT_PATTERNS)


def _matches_any(message: str, patterns: list[str]) -> bool:
    text = _normalize(message)
    return any(re.search(pattern, text) for pattern in patterns)


def _contains_personal_marker(message: str) -> bool:
    text = f" {_normalize(message)} "
    return any(marker in text for marker in PERSONAL_MARKERS)


def _looks_like_declarative_personal_fact(message: str) -> bool:
    text = _normalize(message)
    if not _contains_personal_marker(text):
        return False
    if _looks_like_noise(text):
        return False
    if any(marker in text for marker in TEMPORARY_MARKERS):
        return False
    return _matches_any(text, STABLE_FACT_PATTERNS)


async def _call_gate_llm(message: str) -> str:
    """Use the local chat model only for borderline memory-worthiness decisions."""
    prompt = (
        "You are a memory gate for a personal AI assistant.\n"
        "Decide whether the latest USER message contains stable personal information worth storing long-term.\n"
        "Return ONLY compact JSON with fields: decision, reason.\n"
        'decision must be one of: "save", "ignore".\n'
        "Save stable personal facts like identity, family facts, work/education facts, health facts, stable preferences, or long-term goals.\n"
        "Ignore generic questions, requests, filler, and temporary conversational noise.\n\n"
        f"USER MESSAGE: {message}"
    )
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": CHAT_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0},
            },
            timeout=90.0,
        )
        response.raise_for_status()
        return response.json()["response"]


def _parse_gate_response(raw: str) -> dict | None:
    """Parse the gate model response, tolerating minor format drift."""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass

    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass

    lowered = raw.lower()
    if "save" in lowered and "ignore" not in lowered:
        return {"decision": "save", "reason": "llm_text_save"}
    if "ignore" in lowered:
        return {"decision": "ignore", "reason": "llm_text_ignore"}
    return None


async def classify_memory_worthiness(message: str) -> dict:
    """Return a save/ignore decision with an audit-friendly reason."""
    normalized = _normalize(message)
    if not normalized:
        return {"decision": "ignore", "reason": "empty_message", "source": "rule"}

    remember_intent = _has_remember_intent(normalized)
    high_value = _matches_any(normalized, HIGH_VALUE_PATTERNS)
    stable_declarative_fact = _looks_like_declarative_personal_fact(normalized)
    borderline = _matches_any(normalized, BORDERLINE_PATTERNS)
    noise = _looks_like_noise(normalized)
    personal_marker = _contains_personal_marker(normalized)

    if high_value or stable_declarative_fact:
        return {"decision": "save", "reason": "stable_personal_fact", "source": "rule"}

    if remember_intent and (high_value or personal_marker) and not noise:
        return {"decision": "save", "reason": "explicit_remember_intent", "source": "rule"}

    if noise and not remember_intent:
        return {"decision": "ignore", "reason": "conversational_noise_or_question", "source": "rule"}

    if remember_intent or borderline or personal_marker:
        try:
            raw = await _call_gate_llm(message)
            parsed = _parse_gate_response(raw)
            if not parsed:
                raise ValueError("Unparseable gate response")
            decision = parsed.get("decision", "ignore").lower()
            if decision not in {"save", "ignore"}:
                decision = "ignore"
            return {
                "decision": decision,
                "reason": parsed.get("reason", "llm_borderline_decision"),
                "source": "llm",
            }
        except Exception:
            logger.exception("Memory gate LLM classification failed")
            return {"decision": "ignore", "reason": "llm_gate_failed", "source": "fallback"}

    return {"decision": "ignore", "reason": "no_stable_personal_fact_detected", "source": "rule"}
