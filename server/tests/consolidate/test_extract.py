import json
import logging
from pathlib import Path

import pytest

from lihme.config import load_settings
from lihme.consolidate.extract import CANDIDATE_SCHEMA, Candidate, extract_candidates
from lihme.runtime.base import ChatMessage, JsonOutputError
from lihme.runtime.fake import FakeRuntime
from lihme.store.models import Turn


def _t(i, content, role="user", redacted=False, at="2026-03-01 10:00:00"):
    return Turn(i, 1, role, content, at, redacted, "seed")


def _fact(**kw):
    base = dict(entity="user", attribute="city", value="Pune", valid_from=None, source_turn_index=1)
    return {**base, **kw}


def _run(facts, turns, prior=""):
    rt = FakeRuntime(json_replies=[{"facts": facts}])
    return rt, extract_candidates(rt, turns, prior, cancel=None)


TURNS = [_t(10, "I live in Pune."), _t(11, "Sure.", role="assistant"), _t(12, "I work at Kestrel Labs in Pune.")]


def _prompt(rt):
    msgs = rt.calls[0][1][0]
    return "\n".join(m.content for m in msgs)


def test_extract_maps_turn_ids():
    _, out = _run([_fact(source_turn_index=2, attribute="company", value="Kestrel Labs")], TURNS)
    assert out[0].source_turn_ids == (12,)
    assert isinstance(out[0], Candidate)


def test_extract_canonicalises_attribute():
    _, out = _run([_fact(attribute="Job", entity="User", value="Kestrel Labs", source_turn_index=2)], TURNS)
    assert (out[0].attribute, out[0].entity, out[0].value, out[0].value_type) == (
        "profession", "user", "kestrel_labs", "text")


def test_code_fills_topic_importance_statement_and_type():
    turns = [_t(1, "My mom is 50 and I was born 12 August 2004.")]
    _, out = _run([_fact(entity="mother", attribute="age", value="50"),
                   _fact(attribute="birth_date", value="12 August 2004"),
                   _fact(attribute="city", value="Pune", source_turn_index=1)], turns)
    age, born = out[0], out[1]
    assert (age.topic_path, age.value_type, age.statement) == (("Family",), "number", "The user's mother's age is 50.")
    assert (born.topic_path, born.importance, born.value_type) == (("Identity",), 0.9, "date")
    assert len(out) == 2  # Pune is not in the text


def test_other_and_unknown_attributes_or_entities_dropped():
    turns = [_t(1, "I live in Pune with Kim.")]
    _, out = _run([_fact(attribute="other", value="Pune"), _fact(attribute="pet_name", value="Pune"),
                   _fact(entity="cat", value="Pune"), _fact()], turns)
    assert [(c.entity, c.attribute) for c in out] == [("user", "city")]


def test_schema_has_only_small_item_with_enums():
    item = CANDIDATE_SCHEMA["properties"]["facts"]["items"]
    assert set(item["properties"]) == {"entity", "attribute", "value", "valid_from", "source_turn_index"}
    assert "other" in item["properties"]["attribute"]["enum"] and "user" in item["properties"]["entity"]["enum"]


def test_prompt_is_short_and_generic():
    from lihme.consolidate.extract import SYSTEM_PROMPT
    body = SYSTEM_PROMPT.split("Today is", 1)[0]
    assert len([ln for ln in body.splitlines() if ln.strip()]) <= 12
    for word in ("Aarav", "Pune", "Indore", "Kestrel", "Brightline", "Northbridge", "Kabir", "Jaipur", "Goa"):
        assert word not in SYSTEM_PROMPT


def test_noise_turns_not_sent():
    turns = [_t(1, "I live in Pune."), _t(2, "thanks"), _t(3, "I like tea.")]
    rt, out = _run([_fact(source_turn_index=2, attribute="favorite_food", value="tea")], turns)
    p = _prompt(rt)
    assert "thanks" not in p and "Sure." not in p
    assert "[2] I like tea." in p
    assert out[0].source_turn_ids == (3,)


def test_today_line_present():
    rt, _ = _run([], [_t(1, "I live in Pune.", at="2026-03-01 10:00:00"),
                      _t(2, "I like tea.", at="2026-03-05T08:00:00+00:00")], prior="Lives in Indore")
    p = rt.calls[0][1][0][1].content
    assert "Today is 2026-03-05." in p
    assert rt.calls[0][1][2] == 768
    assert rt.calls[0][1][1] is CANDIDATE_SCHEMA


def test_known_so_far_never_sent():
    rt, _ = _run([], TURNS, prior="Lives in Indore")
    assert "Known so far" not in _prompt(rt) and "Indore" not in rt.calls[0][1][0][1].content


def test_no_sendable_turns_skips_model():
    rt = FakeRuntime()
    turns = [_t(1, "thanks"), _t(2, "hi", role="assistant"), _t(3, "[removed]"),
             _t(4, "I live in Pune.", redacted=True)]
    assert extract_candidates(rt, turns, "", cancel=None) == []
    assert rt.calls == []


def test_invalid_items_dropped_individually(caplog):
    good = _fact()
    bad = [_fact(entity=""), _fact(value=""), _fact(value=3), _fact(attribute="other"),
           _fact(source_turn_index=9), _fact(source_turn_index=True), _fact(entity="cat"), "junk"]
    with caplog.at_level(logging.WARNING):
        _, out = _run(bad + [good], TURNS)
    assert len(out) == 1
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == len(bad)


def test_valid_from_normalised():
    _, out = _run([_fact(valid_from="2026-02-01T00:00:00"),
                   _fact(attribute="company", value="Kestrel Labs", source_turn_index=2, valid_from="last month")], TURNS)
    assert (out[0].importance, out[0].valid_from) == (0.8, "2026-02-01")
    assert out[1].valid_from is None


def test_dedup_unions_sources():
    _, out = _run([_fact(source_turn_index=1), _fact(source_turn_index=2, value="pune")], TURNS)
    assert len(out) == 1
    assert out[0].source_turn_ids == (10, 12)


def test_malformed_response_raises():
    rt = FakeRuntime(json_replies=["not json"])
    with pytest.raises(JsonOutputError):
        extract_candidates(rt, TURNS, "", cancel=None)


@pytest.mark.slow
def test_real_model_session_01():
    pytest.importorskip("llama_cpp")
    s = load_settings(env={})
    if not s.chat_model_path.exists():
        pytest.skip("GGUF models missing; run `lihme fetch-models`")
    from lihme.runtime.llamacpp import LlamaCppRuntime

    raw = json.loads((Path(__file__).parents[3] / "seed/aarav/sessions/01.json").read_text("utf-8"))
    turns = [_t(100 + i, x["content"], role=x["role"], at="2026-02-24 13:30:00")
             for i, x in enumerate(raw["turns"])]
    out = extract_candidates(LlamaCppRuntime(s), turns, "", cancel=None)
    for c in out:
        print(c)
    ids = {t.id for t in turns if t.role == "user"}
    assert len(out) >= 3
    assert all(set(c.source_turn_ids) <= ids and c.source_turn_ids for c in out)


def test_extract_date_value_iso():
    _, out = _run([_fact(attribute="birth_date", value="12 August 2004")], TURNS)
    assert out[0].value == "2004-08-12"


def test_hallucinated_value_dropped():
    _, out = _run([_fact(entity="user", attribute="name", value="Zorblax Quimby", source_turn_index=1)], TURNS)
    assert out == []


def test_grounded_value_kept_and_date_exempt():
    _, out = _run([_fact(value="Pune"), _fact(attribute="birth_date", value="12 August 2004")], TURNS)
    assert [c.value for c in out] == ["pune", "2004-08-12"]


def test_wrong_source_index_repointed_to_grounding_turn():
    _, out = _run([_fact(value="Kestrel Labs", attribute="company", source_turn_index=1)], TURNS)
    assert out[0].source_turn_ids == (12,)


def test_number_absent_from_turn_dropped_present_kept():
    turns = [_t(1, "My CGPA is 8.4 and I am 21.")]
    _, out = _run([_fact(attribute="cgpa", value="8.1"),
                   _fact(attribute="cgpa", value="8.4"),
                   _fact(attribute="age", value="21"),
                   _fact(attribute="age", value="2")], turns)
    assert sorted((c.attribute, c.value) for c in out) == [("age", "21"), ("cgpa", "8.4")]


def test_self_name_requires_introduction():
    turns = [_t(1, "Hi, I'm Jo Park, nice to meet you."), _t(2, "My friend Kim Lee is great.")]
    _, out = _run([_fact(attribute="name", value="Jo Park", source_turn_index=1),
                   _fact(attribute="name", value="Kim Lee", source_turn_index=2),
                   _fact(entity="friend", attribute="name", value="Kim Lee", source_turn_index=2)], turns)
    assert [(c.entity, c.value) for c in out] == [("user", "jo_park"), ("friend", "kim_lee")]


def test_visited_place_needs_travel_word():
    turns = [_t(1, "The evenings in Pune are breezy."), _t(2, "I visited Goa last winter.")]
    _, out = _run([_fact(attribute="visited_place", value="Pune", source_turn_index=1),
                   _fact(attribute="visited_place", value="Goa", source_turn_index=2)], turns)
    assert [c.value for c in out] == ["goa"]


def test_numeric_value_on_text_attribute_dropped():
    turns = [_t(1, "It is 41 degrees today and I am 21.")]
    _, out = _run([_fact(attribute="degree", value="41"), _fact(attribute="age", value="21")], turns)
    assert [(c.attribute, c.value) for c in out] == [("age", "21")]
