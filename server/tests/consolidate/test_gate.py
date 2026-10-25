import json
from pathlib import Path

import pytest

from lihme.consolidate.gate import is_noise_turn

EXPECTED_NOISE = 2
SEED = Path(__file__).resolve().parents[3] / "seed" / "aarav"


def _turns():
    for path in sorted((SEED / "sessions").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for i, t in enumerate(data["turns"]):
            if t["role"] == "user":
                yield data["session"], i, t["content"]


def test_fact_inside_question_kept():
    assert not is_noise_turn("I'm allergic to peanuts, what snacks are safe?")


def test_marker_question_kept():
    assert not is_noise_turn("What snacks are safe for my allergy?")


@pytest.mark.parametrize("text", ["thanks", "Thank you!", "ok", "Okay.", "hi", "Hello!", "cool", "bye", "lol", "thanks so much", "ok bye for now", "ok, that’s all", "", "   \n "])
def test_noise(text):
    assert is_noise_turn(text)


@pytest.mark.parametrize("text", ["what's the weather like?", "How do you sort a list in python?", "Can you explain recursion"])
def test_pure_question_is_noise(text):
    assert is_noise_turn(text)


@pytest.mark.parametrize(
    "text",
    [
        "my sister works as a doctor",
        "My name is Aarav",
        "I live in Pune",
        "I am 21 years old",
        "remember that the deadline is Friday",
        "don't forget the meeting",
        "Hi! I'm Aarav, nice to meet you.",
        "thanks, I moved to Pune last week",
        "We have a dog",
        "ok so I moved to Pune",
        "ok Priya lives Delhi",
        "Thanks!!! Pune is great",
        "I’m allergic to peanuts",
        "don’t forget the meeting?",
        "thanks, Priya lives in Delhi",
        "Rust is a good language",
        "Good so far, the commute is long. Anyway, how is your day going?",
    ],
)
def test_statement_kept(text):
    assert not is_noise_turn(text)


def test_seed_cited_turns_never_noise():
    turns = {(s, i): c for s, i, c in _turns()}
    key = json.loads((SEED / "answer_key.json").read_text(encoding="utf-8"))
    assert key
    for fact in key:
        src = fact["source"]
        text = turns[(src["session"], src["turn_index"])]
        assert not is_noise_turn(text), (src, text)


def test_seed_noise_report():
    allt = list(_turns())
    noisy = [(s, i, c) for s, i, c in allt if is_noise_turn(c)]
    print(f"\nnoise: {len(noisy)}/{len(allt)} user turns")
    for s, i, c in noisy:
        print(f"  {s}:{i} {c!r}")
    assert len(noisy) == EXPECTED_NOISE
    assert any(s == "05" for s, _, _ in noisy), "weather session should contain noise"
