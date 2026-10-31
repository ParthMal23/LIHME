import json
import logging
import re
from pathlib import Path

import pytest

from lihme.config import load_settings
from lihme.consolidate.extract import (
    CANDIDATE_SCHEMA,
    MAX_TOKENS,
    MAX_TURN_CHUNKS,
    SYSTEM_PROMPT,
    Candidate,
    KnownLabels,
    extract_candidates,
    split_turn,
    turn_budget,
)
from lihme.runtime.base import JsonOutputError
from lihme.runtime.fake import FakeRuntime
from lihme.store.models import Turn

SEED = Path(__file__).parents[3] / "seed/aarav"


def _t(i, content, role="user", redacted=False, at="2026-03-01 10:00:00"):
    return Turn(i, 1, role, content, at, redacted, "seed")


def _fact(**kw):
    base = dict(entity="user", attribute="city", value="Pune", statement="The user lives in Pune.",
                importance=0.8, valid_from=None, source_turn_index=1)
    return {**base, **kw}


def _run(facts, turns, labels=KnownLabels(), on_drop=None):
    rt = FakeRuntime(json_replies=[{"facts": facts}])
    return rt, extract_candidates(rt, turns, labels, cancel=None, on_drop=on_drop)


TURNS = [_t(10, "I live in Pune and work at Kestrel Labs.")]


def _user_msg(rt):
    return rt.calls[0][1][0][1].content


def test_extract_maps_turn_ids():
    _, out = _run([_fact(attribute="company", value="Kestrel Labs")], TURNS)
    assert out[0].source_turn_ids == (10,)
    assert isinstance(out[0], Candidate)


def test_free_labels_canonicalised_not_restricted():
    _, out = _run([_fact(attribute="Job", entity="User", value="Kestrel Labs"),
                   _fact(attribute="Pet Name", entity="Mom", value="Pune")], TURNS)
    assert [(c.entity, c.attribute, c.value) for c in out] == [
        ("user", "profession", "kestrel_labs"), ("mother", "pet_name", "pune")]


def test_model_statement_and_importance_kept():
    _, out = _run([_fact(statement=" The user lives in Pune. ", importance=0.35)], TURNS)
    assert (out[0].statement, out[0].importance) == ("The user lives in Pune.", 0.35)


def test_importance_clamped_and_bad_importance_dropped():
    _, out = _run([_fact(importance=3), _fact(attribute="company", value="Kestrel", importance="high")], TURNS)
    assert [c.importance for c in out] == [1.0]


def test_value_type_derived_from_value():
    turns = [_t(1, "My mom is 50 and I was born 12 August 2004 in Pune.")]
    _, out = _run([_fact(entity="mother", attribute="age", value="50"),
                   _fact(attribute="birthday", value="12 August 2004"),
                   _fact(attribute="city", value="Pune")], turns)
    assert [(c.value, c.value_type) for c in out] == [("50", "number"), ("2004-08-12", "date"), ("pune", "text")]


def test_topic_path_derived_without_lists():
    _, out = _run([_fact(attribute="favorite_food"), _fact(entity="older sister", attribute="job"),
                   _fact(entity="cousin", attribute="name", value="Kestrel")], TURNS)
    assert [c.topic_path for c in out] == [("Favorite food",), ("People", "Older sister"),
                                           ("People", "Cousin", "Kestrel")]


def test_other_label_is_kept():
    _, out = _run([_fact(attribute="other")], TURNS)
    assert [c.attribute for c in out] == ["other"]


def test_schema_has_free_string_labels():
    item = CANDIDATE_SCHEMA["properties"]["facts"]["items"]
    assert set(item["properties"]) == {"entity", "attribute", "value", "statement", "importance",
                                       "valid_from", "source_turn_index", "ended"}
    assert item["properties"]["ended"] == {"type": "boolean"} and "ended" not in item["required"]
    assert "enum" not in item["properties"]["entity"] and "enum" not in item["properties"]["attribute"]


def test_known_labels_line_sent():
    rt, _ = _run([], TURNS, KnownLabels(("user", "sister"), ("city", "hobby")))
    assert "Labels already used: entities: user, sister; attributes: city, hobby" in _user_msg(rt)


def test_empty_known_labels_line_says_none():
    rt, _ = _run([], TURNS)
    assert "Labels already used: none" in _user_msg(rt)


def test_noise_turns_not_sent():
    turns = [_t(1, "thanks"), _t(2, "Sure.", role="assistant"), _t(3, "I like tea.")]
    rt, out = _run([_fact(attribute="drink", value="tea")], turns)
    p = _user_msg(rt)
    assert "thanks" not in p and "Sure." not in p
    assert "[1] I like tea." in p
    assert out[0].source_turn_ids == (3,)


def test_today_line_and_call_shape():
    rt, _ = _run([], [_t(1, "I live in Pune.", at="2026-03-01 10:00:00"),
                      _t(2, "I like tea.", at="2026-03-05T08:00:00+00:00")])
    assert "Today is 2026-03-05." in _user_msg(rt)
    assert rt.calls[0][1][2] == 768
    assert rt.calls[0][1][1] is CANDIDATE_SCHEMA


def test_no_sendable_turns_skips_model():
    rt = FakeRuntime()
    turns = [_t(1, "thanks"), _t(2, "hi", role="assistant"), _t(3, "[removed]"),
             _t(4, "I live in Pune.", redacted=True)]
    assert extract_candidates(rt, turns, KnownLabels(), cancel=None) == []
    assert rt.calls == []


def test_invalid_items_dropped_and_reported(caplog):
    bad = [_fact(entity=""), _fact(value=""), _fact(value=3), _fact(statement=""), _fact(attribute="!!"),
           _fact(source_turn_index=9), _fact(source_turn_index=True), "junk"]
    drops = []
    with caplog.at_level(logging.WARNING):
        _, out = _run(bad + [_fact()], TURNS, on_drop=lambda reason, item: drops.append(reason))
    assert len(out) == 1
    assert len(drops) == len(bad) and all(drops)
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == len(bad)


def test_valid_from_normalised():
    _, out = _run([_fact(valid_from="2026-02-01T00:00:00"),
                   _fact(attribute="company", value="Kestrel Labs", valid_from="last month")], TURNS)
    assert out[0].valid_from == "2026-02-01" and out[1].valid_from is None


def test_dedup_keeps_most_important():
    _, out = _run([_fact(), _fact(value="pune", importance=0.9)], TURNS)
    assert len(out) == 1 and out[0].importance == 0.9


def test_malformed_response_raises():
    rt = FakeRuntime(json_replies=["not json"])
    with pytest.raises(JsonOutputError):
        extract_candidates(rt, TURNS, KnownLabels(), cancel=None)


def test_hallucinated_value_dropped():
    _, out = _run([_fact(attribute="name", value="Zorblax Quimby")], TURNS)
    assert out == []


def test_date_exempt_from_grounding():
    _, out = _run([_fact(attribute="birthday", value="12 August 2004")], TURNS)
    assert out[0].value == "2004-08-12"


def test_every_number_must_appear_as_whole_number():
    turns = [_t(1, "My CGPA is 8.4 and I am 21.")]
    _, out = _run([_fact(attribute="cgpa", value="8.1"), _fact(attribute="cgpa", value="8.4"),
                   _fact(attribute="age", value="21"), _fact(attribute="age", value="2"),
                   _fact(attribute="age", value="25 years"), _fact(attribute="age", value="21 years")], turns)
    assert sorted(c.value for c in out) == ["21", "21_years", "8.4"]


def test_short_value_needs_whole_word():
    turns = [_t(1, "I play go on weekends.")]
    _, out = _run([_fact(attribute="game", value="go"), _fact(attribute="game", value="we")], turns)
    assert [c.value for c in out] == ["go"]


def test_stopwords_do_not_ground():
    _, out = _run([_fact(attribute="pet", value="the cat")], [_t(1, "I went to the shop.")])
    assert out == []


@pytest.mark.parametrize("v", ["unknown", "Null", "N/A", "none"])
def test_placeholder_values_dropped(v):
    _, out = _run([_fact(value=v)], [_t(1, f"My city is {v}.")])
    assert out == []


def _seed_terms() -> set[str]:
    """Every answer-key value plus every capitalised mid-sentence word in the seed sessions."""
    key = json.loads((SEED / "answer_key.json").read_text("utf-8"))
    terms = {e["value"] for e in key}
    for path in (SEED / "sessions").glob("*.json"):
        for t in json.loads(path.read_text("utf-8"))["turns"]:
            for sentence in re.split(r"[.!?]", t["content"]):
                words = (w.strip(",;:'\"()") for w in sentence.split()[1:])
                terms |= {w for w in words if len(w) > 1 and w[0].isupper() and not w.startswith("I'")}
    return terms


def test_prompts_share_nothing_with_seed():
    from lihme.consolidate import reconcile
    from lihme.consolidate.extract import SYSTEM_PROMPT

    terms = _seed_terms()
    assert len(terms) > 40
    for prompt in (SYSTEM_PROMPT, reconcile.SYSTEM_PROMPT):
        leaked = [t for t in terms if re.search(rf"(?<![\w.]){re.escape(t)}(?!\w)", prompt, re.I)]
        assert leaked == []


@pytest.mark.slow
def test_real_model_session_01():
    pytest.importorskip("llama_cpp")
    s = load_settings(env={})
    if not s.chat_model_path.exists():
        pytest.skip("GGUF models missing; run `lihme fetch-models`")
    from lihme.runtime.llamacpp import LlamaCppRuntime

    raw = json.loads((SEED / "sessions/01.json").read_text("utf-8"))
    turns = [_t(100 + i, x["content"], role=x["role"], at="2026-02-24 13:30:00")
             for i, x in enumerate(raw["turns"])]
    out = extract_candidates(LlamaCppRuntime(s), turns, KnownLabels(), cancel=None)
    for c in out:
        print(c)
    ids = {t.id for t in turns if t.role == "user"}
    assert len(out) >= 3
    assert all(set(c.source_turn_ids) <= ids and c.source_turn_ids for c in out)


@pytest.mark.parametrize("value, want", [("Zoë", "zoë"), ("São Paulo", "são_paulo"), ("C++", "c++"),
                                         ("पुणे", "पुणे")])
def test_unicode_and_symbol_values_kept(value, want):
    _, out = _run([_fact(attribute="note", value=value)], [_t(1, f"Remember {value} please.")])
    assert [c.value for c in out] == [want]


def test_cpp_and_csharp_are_distinct_candidates():
    _, out = _run([_fact(attribute="language", value="C++"), _fact(attribute="language", value="C#")],
                  [_t(1, "I code in C++ and C#.")])
    assert sorted(c.value for c in out) == ["c#", "c++"]


def test_empty_canonical_value_dropped():
    drops = []
    _, out = _run([_fact(attribute="mood", value="—")], [_t(1, "I said — and left.")],
                  on_drop=lambda reason, item: drops.append(reason))
    assert out == [] and drops == ["value has no letters or digits"]


def _paras(n, words=8):
    return "\n\n".join(f"para{i} " + " ".join(["chess"] * words) for i in range(n))


def test_short_turn_single_call():
    rt, _ = _run([], [_t(1, _paras(3))])
    assert len([c for c in rt.calls if c[0] == "complete_json"]) == 1


def test_long_turn_chunked_on_paragraphs():
    rt = FakeRuntime(json_replies=[{"facts": []}, {"facts": [_fact(attribute="game", value="chess")]}])
    out = extract_candidates(rt, [_t(7, _paras(4))], KnownLabels(), cancel=None, max_turn_tokens=20)
    msgs = [c[1][0][1].content for c in rt.calls if c[0] == "complete_json"]
    assert len(msgs) == 2
    assert "para0" in msgs[0] and "para1" in msgs[0] and "para2" not in msgs[0]
    assert "para2" in msgs[1] and "para3" in msgs[1]
    assert [(c.value, c.source_turn_ids) for c in out] == [("chess", (7,))]


def test_over_long_paragraph_cut_by_words():
    rt = FakeRuntime()
    extract_candidates(rt, [_t(1, " ".join(["chess"] * 50))], KnownLabels(), cancel=None, max_turn_tokens=20)
    msgs = [c[1][0][1].content for c in rt.calls if c[0] == "complete_json"]
    assert len(msgs) == 3 and all(m.count("chess") <= 20 for m in msgs)


def test_chunks_capped_and_truncation_reported():
    rt, drops = FakeRuntime(), []
    extract_candidates(rt, [_t(1, _paras(10))], KnownLabels(), cancel=None, max_turn_tokens=9,
                       on_drop=lambda reason, item: drops.append((reason, item)))
    assert len([c for c in rt.calls if c[0] == "complete_json"]) == MAX_TURN_CHUNKS
    assert drops == [("turn truncated", {"turn_id": 1, "chunks": 10, "kept": MAX_TURN_CHUNKS})]


def test_unspaced_text_cut_by_characters():
    chunks = split_turn("我" * 3000, len, 1000)
    assert len(chunks) >= 3 and all(len(c) <= 1000 for c in chunks) and "".join(chunks) == "我" * 3000


@pytest.mark.parametrize("value, text, kept", [
    ("Müller", "Frau Müller teaches me maths.", True),
    ("Müller", "I spoke to the caller today.", False),
    ("cat", "I like concatenation.", False),
    ("José Martinez", "My friend José Martinez visited.", True),
])
def test_grounding_matches_whole_unicode_words(value, text, kept):
    _, out = _run([_fact(attribute="note", value=value)], [_t(1, text)])
    assert bool(out) is kept


def test_turn_budget_capped_by_context():
    count = FakeRuntime().count_tokens
    header = ["Today is 2026-10-31.", KnownLabels().line()]
    assert turn_budget(count, header, 1500, n_ctx=100_000) == 1500
    overhead = count(SYSTEM_PROMPT) + count("\n".join(header))
    tight = turn_budget(count, header, 1500, n_ctx=overhead + MAX_TOKENS + 300)
    assert 0 < tight < 300


def test_small_context_chunks_turn():
    rt = FakeRuntime()
    n_ctx = FakeRuntime().count_tokens(SYSTEM_PROMPT) + MAX_TOKENS + 120
    extract_candidates(rt, [_t(1, _paras(4, words=30))], KnownLabels(), cancel=None, n_ctx=n_ctx)
    assert len([c for c in rt.calls if c[0] == "complete_json"]) > 1


def _ctx_run(facts, target, context):
    rt = FakeRuntime(json_replies=[{"facts": facts}])
    return rt, extract_candidates(rt, [target], KnownLabels(), context=context, cancel=None)


CTX = [_t(1, "My sister Diya just got back from Oslo."), _t(2, "Any allergies I should know about?", "assistant")]


def test_context_turns_sent_read_only_and_index_points_at_target():
    rt, out = _ctx_run([_fact(attribute="allergy", value="peanuts")], _t(3, "Peanuts, badly."), CTX)
    msg = _user_msg(rt)
    assert ("Context (do not extract from it):\nuser: My sister Diya just got back from Oslo.\n"
            "assistant: Any allergies I should know about?\n[1] Peanuts, badly.") in msg
    assert [(c.value, c.source_turn_ids) for c in out] == [("peanuts", (3,))]


def test_value_grounded_in_previous_user_turn_but_not_assistant_alone():
    facts = [_fact(entity="sister:diya", attribute="job", value="doctor"),
             _fact(entity="sister:diya", attribute="trip", value="Oslo"),
             _fact(attribute="pet", value="allergies")]
    _, out = _ctx_run(facts, _t(3, "She's a doctor."), CTX)
    assert [(c.entity, c.value) for c in out] == [("sister:diya", "doctor"), ("sister:diya", "oslo")]


def test_context_turn_capped():
    long = _t(1, " ".join(f"w{i}" for i in range(2000)))
    rt, _ = _ctx_run([], _t(3, "I like tea."), [long])
    assert FakeRuntime().count_tokens(_user_msg(rt)) < 400


def test_ungrounded_person_name_falls_back_to_relation():
    _, out = _run([_fact(entity="friend:zorblax", attribute="age", value="Pune")], TURNS)
    assert out[0].entity == "friend"


def test_two_friends_stay_distinct_in_one_turn():
    turns = [_t(1, "My friend Kabir is 21 and my friend Rohan is 25.")]
    _, out = _run([_fact(entity="friend", attribute="name", value="Kabir"),
                   _fact(entity="friend:kabir", attribute="age", value="21"),
                   _fact(entity="friend", attribute="name", value="Rohan"),
                   _fact(entity="friend:rohan", attribute="age", value="25")], turns)
    assert sorted((c.entity, c.attribute, c.value) for c in out) == [
        ("friend:kabir", "age", "21"), ("friend:kabir", "name", "kabir"),
        ("friend:rohan", "age", "25"), ("friend:rohan", "name", "rohan")]


def test_ended_flag_parsed():
    turns = [_t(1, "I'm not in the rowing club anymore.")]
    _, out = _run([_fact(attribute="club", value="rowing club", ended=True),
                   _fact(attribute="sport", value="rowing", ended="yes")], turns)
    assert [(c.value, c.ended) for c in out] == [("rowing_club", True), ("rowing", False)]


def test_prompt_explains_person_keys_and_ended_generically():
    assert "relation:name" in SYSTEM_PROMPT and "ended" in SYSTEM_PROMPT
    assert "Context (do not extract from it)" in SYSTEM_PROMPT
