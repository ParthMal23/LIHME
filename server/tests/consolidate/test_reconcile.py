import json
from functools import partial

import pytest

from lihme.consolidate.extract import Candidate
from lihme.consolidate.reconcile import Decision, apply_decision, decide
from lihme.runtime.base import JsonOutputError
from lihme.runtime.fake import FakeRuntime
from lihme.store.db import connect, migrate
from lihme.store.facts import add_fact, get_fact, list_facts, retire_fact
from lihme.store.models import FactInput
from lihme.store.turns import append_turn


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    migrate(c, None)
    c.execute("INSERT INTO sessions(key, client) VALUES ('s1', 'test')")
    return c


@pytest.fixture
def embed():
    return partial(FakeRuntime().embed, kind="document")


def _cand(value="Pune", attribute="city", turns=(1,)):
    return Candidate("user", attribute, value, "text", f"The user: {attribute} {value}",
                     ("Places",), None, 0.7, tuple(turns))


def _existing(conn, embed, value="Indore", attribute="city", by="consolidator"):
    fi = FactInput("user", attribute, value, "text", f"user {attribute} {value}", 0.5)
    return add_fact(conn, embed, fi, [], by)


def _similar(conn, fid):
    return [get_fact(conn, fid)]


def _log_kinds(conn):
    return [r[0] for r in conn.execute("SELECT kind FROM activity_log ORDER BY id")]


def test_changed_value_asks_model_then_updates(conn, embed):
    fid = _existing(conn, embed, 'Analyst', 'profession')
    rt = FakeRuntime(json_replies=[{"action": "UPDATE", "fact_id": fid}])
    d = decide(rt, _cand('Engineer', 'profession'), _similar(conn, fid), cancel=None)
    assert d == Decision("UPDATE", fid) and len(rt.calls) == 1
    t = append_turn(conn, embed, 1, "user", "I live in Pune")
    res = apply_decision(conn, embed, _cand('Engineer', 'profession', turns=(t,)), d)
    assert res.action == "UPDATE"
    assert [f.value for f in list_facts(conn)] == ["Engineer"]
    assert get_fact(conn, fid).status == "retired"


def test_no_attribute_is_forced_to_update(conn, embed):
    fid = _existing(conn, embed, "Indore", "city")
    rt = FakeRuntime(json_replies=[{"action": "ADD", "fact_id": None}])
    assert decide(rt, _cand("Pune", "city"), _similar(conn, fid), cancel=None) == Decision("ADD", None)
    assert len(rt.calls) == 1


def test_schema_and_prompt_have_no_retire():
    from lihme.consolidate.reconcile import DECISION_SCHEMA, SYSTEM_PROMPT
    assert DECISION_SCHEMA["properties"]["action"]["enum"] == ["ADD", "UPDATE", "NOOP"]
    assert "RETIRE" not in SYSTEM_PROMPT


def test_same_value_is_noop(conn, embed):
    fid = _existing(conn, embed, "Pune")
    rt = FakeRuntime()
    d = decide(rt, _cand(), _similar(conn, fid), cancel=None)
    assert d == Decision("NOOP", fid) and rt.calls == []
    res = apply_decision(conn, embed, _cand(), d)
    assert res.fact_id == fid and len(list_facts(conn)) == 1
    assert _log_kinds(conn) == ["reconcile.noop"]


def test_user_edited_fact_becomes_suggestion(conn, embed):
    fid = _existing(conn, embed, by="user")
    res = apply_decision(conn, embed, _cand(), Decision("UPDATE", fid))
    assert res.suggestion_id is not None
    assert get_fact(conn, fid).status == "active" and len(list_facts(conn)) == 1
    row = conn.execute("SELECT fact_id, candidate_json, status FROM suggestions").fetchone()
    assert row["fact_id"] == fid and row["status"] == "pending"
    assert json.loads(row["candidate_json"])["value"] == "Pune"
    assert _log_kinds(conn) == ["reconcile.suggestion"]


def test_retire_keeps_row(conn, embed):
    fid = _existing(conn, embed)
    res = apply_decision(conn, embed, _cand(), Decision("RETIRE", fid))
    assert res.action == "RETIRE"
    assert get_fact(conn, fid).status == "retired"
    assert conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 1


def test_mcp_sourced_fact_created_by_mcp(conn, embed):
    t = append_turn(conn, embed, 1, "user", "I live in Pune", source="mcp")
    res = apply_decision(conn, embed, _cand(turns=(t,)), Decision("ADD", None))
    assert get_fact(conn, res.fact_id).created_by == "mcp"


def test_mixed_sources_created_by_consolidator(conn, embed):
    a = append_turn(conn, embed, 1, "user", "I live in Pune", source="mcp")
    b = append_turn(conn, embed, 1, "user", "Pune it is", source="chat")
    res = apply_decision(conn, embed, _cand(turns=(a, b)), Decision("ADD", None))
    assert get_fact(conn, res.fact_id).created_by == "consolidator"
    assert get_fact(conn, res.fact_id).topic_id is not None
    assert _log_kinds(conn) == ["reconcile.add"]


def test_llm_decision_add(conn, embed):
    fid = _existing(conn, embed, attribute="hobby", value="chess")
    rt = FakeRuntime(json_replies=[{"action": "ADD", "fact_id": None}])
    d = decide(rt, _cand("go", "hobby"), _similar(conn, fid), cancel=None)
    assert d == Decision("ADD", None) and len(rt.calls) == 1


def test_unknown_action_coerced_to_add(conn, embed):
    fid = _existing(conn, embed, attribute="hobby", value="chess")
    rt = FakeRuntime(json_replies=[{"action": "RETIRE", "fact_id": 999}])
    assert decide(rt, _cand("go", "hobby"), _similar(conn, fid), cancel=None) == Decision("ADD", None)


def test_unparseable_decision_raises(conn, embed):
    fid = _existing(conn, embed, attribute="hobby", value="chess")
    rt = FakeRuntime(json_replies=["not json"])
    with pytest.raises(JsonOutputError):
        decide(rt, _cand("go", "hobby"), _similar(conn, fid), cancel=None)


def test_retire_user_fact_becomes_suggestion(conn, embed):
    fid = _existing(conn, embed, by="user")
    res = apply_decision(conn, embed, _cand(), Decision("RETIRE", fid))
    assert res.suggestion_id is not None and get_fact(conn, fid).status == "active"


def test_update_against_retired_fact_degrades_to_add(conn, embed):
    fid = _existing(conn, embed)
    retire_fact(conn, fid)
    t = append_turn(conn, embed, 1, "user", "I live in Pune")
    res = apply_decision(conn, embed, _cand(turns=(t,)), Decision("UPDATE", fid))
    assert res.action == "ADD" and res.fact_id != fid
    assert get_fact(conn, res.fact_id).supersedes_id is None


def test_update_unknown_id_degrades_to_add(conn, embed):
    _existing(conn, embed, "Indore", "hobby")
    t = append_turn(conn, embed, 1, "user", "I live in Pune")
    res = apply_decision(conn, embed, _cand(turns=(t,)), Decision("UPDATE", 999))
    assert res.action == "ADD" and len(list_facts(conn)) == 2


def test_retire_unknown_id_degrades_to_noop(conn, embed):
    _existing(conn, embed, "Indore", "hobby")
    t = append_turn(conn, embed, 1, "user", "I live in Pune")
    res = apply_decision(conn, embed, _cand(turns=(t,)), Decision("RETIRE", 999))
    assert res.action == "NOOP" and len(list_facts(conn)) == 1


def test_llm_update_with_valid_id(conn, embed):
    fid = _existing(conn, embed, attribute="hobby", value="chess")
    rt = FakeRuntime(json_replies=[{"action": "UPDATE", "fact_id": fid}])
    assert decide(rt, _cand("go", "hobby"), _similar(conn, fid), cancel=None) == Decision("UPDATE", fid)


def test_no_fact_of_the_entity_adds_without_llm(conn, embed):
    rt = FakeRuntime()
    assert decide(rt, _cand("tea", "drink"), [], cancel=None) == Decision("ADD", None)
    assert rt.calls == []


def test_llm_sees_same_key_facts_first(conn, embed):
    a = _existing(conn, embed, attribute="hobby", value="chess")
    b = _existing(conn, embed, attribute="drink", value="tea")
    rt = FakeRuntime(json_replies=[{"action": "ADD", "fact_id": None}])
    decide(rt, _cand("go", "hobby"), [get_fact(conn, b), get_fact(conn, a)], cancel=None)
    prompt = rt.calls[0][1][0][1].content
    assert prompt.index(f"[{a}]") < prompt.index(f"[{b}]")


def test_llm_retire_becomes_add(conn, embed):
    fid = _existing(conn, embed, attribute="hobby", value="chess")
    rt = FakeRuntime(json_replies=[{"action": "RETIRE", "fact_id": fid}])
    assert decide(rt, _cand("go", "hobby"), _similar(conn, fid), cancel=None) == Decision("ADD", None)


def test_duplicate_suggestion_reuses_pending(conn, embed):
    fid = _existing(conn, embed, by="user")
    first = apply_decision(conn, embed, _cand(), Decision("UPDATE", fid)).suggestion_id
    again = apply_decision(conn, embed, _cand(), Decision("UPDATE", fid)).suggestion_id
    assert first == again and conn.execute("SELECT COUNT(*) FROM suggestions").fetchone()[0] == 1


def test_non_ascii_entity_and_attribute_reach_topic_tree(conn, embed):
    from lihme.consolidate.extract import _topic_path
    from lihme.store.topics import topic_tree

    append_turn(conn, embed, 1, "user", "Zoë lives in पुणे")
    for entity, attribute, value in (("zoë", "city", "पुणे"), ("user", "शहर", "पुणे")):
        cand = Candidate(entity, attribute, value, "text", f"{entity} {attribute} {value}",
                         _topic_path(entity, attribute), None, 0.7, (1,))
        res = apply_decision(conn, embed, cand, Decision("ADD", None))
        assert get_fact(conn, res.fact_id).attribute == attribute
    tree = {n.topic.label: n for n in topic_tree(conn)}
    assert [k.topic.label for k in tree["people"].children] == ["zoë"]
    assert tree["शहर"].fact_count == 1 and tree["people"].children[0].fact_count == 1


# --- fix group B: C5 label drift, I1 turn text and invalid targets, I2 ended, I6 user edits, C6 name guard


def _ended(value="vegetarian", attribute="diet"):
    return Candidate("user", attribute, value, "text", f"The user is no longer {value}.", ("Diet",), None,
                     0.6, (1,), ended=True)


def _prompt(rt):
    return rt.calls[0][1][0][1].content


def test_other_label_same_entity_goes_through_model(conn, embed):
    fid = _existing(conn, embed, "indore", "city")
    rt = FakeRuntime(json_replies=[{"action": "UPDATE", "fact_id": fid}])
    d = decide(rt, _cand("pune", "home_city"), _similar(conn, fid), turn_text="I moved to Pune.")
    assert d == Decision("UPDATE", fid)
    assert f"[{fid}] user / city = indore" in _prompt(rt)
    t = append_turn(conn, embed, 1, "user", "I moved to Pune.")
    res = apply_decision(conn, embed, _cand("pune", "home_city", turns=(t,)), d)
    assert [(f.attribute, f.value) for f in list_facts(conn)] == [("home_city", "pune")]
    assert get_fact(conn, res.fact_id).supersedes_id == fid and get_fact(conn, fid).status == "retired"


def test_decision_sees_the_users_words(conn, embed):
    fid = _existing(conn, embed, "chess", "hobby")
    rt = FakeRuntime(json_replies=[{"action": "ADD", "fact_id": None}])
    decide(rt, _cand("swimming", "hobby"), _similar(conn, fid), turn_text="I also tried swimming once.")
    assert 'User said: "I also tried swimming once."' in _prompt(rt)


def test_related_facts_are_same_entity_and_at_most_five(conn, embed):
    mine = [_existing(conn, embed, f"v{i}", f"attr{i}") for i in range(7)]
    other = add_fact(conn, embed, FactInput("friend:kabir", "city", "goa", "text", "Kabir lives in Goa", 0.5),
                     [], "consolidator")
    rt = FakeRuntime(json_replies=[{"action": "ADD", "fact_id": None}])
    similar = [get_fact(conn, i) for i in (other, *mine)]
    decide(rt, _cand("pune", "city"), similar, turn_text="I live in Pune.")
    p = _prompt(rt)
    assert [f"[{i}]" in p for i in mine] == [True] * 5 + [False] * 2 and f"[{other}]" not in p


def test_other_entity_only_adds_without_model(conn, embed):
    other = add_fact(conn, embed, FactInput("friend:kabir", "city", "goa", "text", "Kabir lives in Goa", 0.5),
                     [], "consolidator")
    rt = FakeRuntime()
    assert decide(rt, _cand("pune", "city"), [get_fact(conn, other)]) == Decision("ADD", None)
    assert rt.calls == []


@pytest.mark.parametrize("reply", [{"action": "UPDATE", "fact_id": 999}, {"action": "NOOP", "fact_id": None},
                                   {"action": "UPDATE", "fact_id": True}])
def test_invalid_target_becomes_noop_with_log_note(conn, embed, reply):
    fid = _existing(conn, embed, "chess", "hobby")
    rt = FakeRuntime(json_replies=[reply])
    d = decide(rt, _cand("go", "hobby"), _similar(conn, fid), turn_text="I play go.")
    assert (d.action, d.fact_id) == ("NOOP", None) and d.note
    apply_decision(conn, embed, _cand("go", "hobby"), d)
    assert len(list_facts(conn)) == 1
    row = conn.execute("SELECT kind, detail_json FROM activity_log").fetchone()
    assert row[0] == "reconcile.noop" and json.loads(row[1])["note"] == d.note


def test_no_longer_retires_the_matching_fact(conn, embed):
    fid = _existing(conn, embed, "vegetarian", "diet")
    rt = FakeRuntime()
    d = decide(rt, _ended(), _similar(conn, fid), turn_text="I'm not vegetarian anymore.")
    assert d == Decision("RETIRE", fid) and rt.calls == []
    res = apply_decision(conn, embed, _ended(), d)
    assert res.action == "RETIRE" and get_fact(conn, fid).status == "retired" and list_facts(conn) == []


def test_no_longer_against_user_fact_becomes_suggestion(conn, embed):
    fid = _existing(conn, embed, "vegetarian", "diet", by="user")
    d = decide(FakeRuntime(), _ended(), _similar(conn, fid), turn_text="I'm not vegetarian anymore.")
    res = apply_decision(conn, embed, _ended(), d)
    assert res.suggestion_id is not None and get_fact(conn, fid).status == "active"
    assert json.loads(conn.execute("SELECT candidate_json FROM suggestions").fetchone()[0])["action"] == "RETIRE"


def test_ended_with_nothing_to_match_is_logged_noop(conn, embed):
    d = decide(FakeRuntime(), _ended(), [], turn_text="I'm not vegetarian anymore.")
    assert (d.action, d.fact_id) == ("NOOP", None) and d.note
    apply_decision(conn, embed, _ended(), d)
    assert list_facts(conn) == [] and _log_kinds(conn) == ["reconcile.noop"]


@pytest.mark.parametrize("reply, expect", [({"action": "NOOP", "fact_id": "ID"}, "RETIRE"),
                                           ({"action": "UPDATE", "fact_id": "ID"}, "RETIRE"),
                                           ({"action": "ADD", "fact_id": None}, "NOOP")])
def test_ended_other_label_asks_model(conn, embed, reply, expect):
    fid = _existing(conn, embed, "rowing_club", "sports_club")
    rt = FakeRuntime(json_replies=[{**reply, "fact_id": fid if reply["fact_id"] else None}])
    d = decide(rt, _ended("rowing_club", "club"), _similar(conn, fid), turn_text="I left the rowing club.")
    assert d.action == expect and "ENDED" in _prompt(rt)
    assert d.fact_id == (fid if expect == "RETIRE" else None)


def test_add_next_to_user_fact_becomes_suggestion(conn, embed):
    fid = _existing(conn, embed, "8.2", "cgpa", by="user")
    res = apply_decision(conn, embed, _cand("8.4", "cgpa"), Decision("ADD", None))
    assert res.suggestion_id is not None and [f.id for f in list_facts(conn)] == [fid]
    assert conn.execute("SELECT fact_id FROM suggestions").fetchone()[0] == fid


def test_update_of_consolidator_fact_next_to_user_fact_becomes_suggestion(conn, embed):
    _existing(conn, embed, "chess", "hobby", by="user")
    other = _existing(conn, embed, "go", "hobby")
    res = apply_decision(conn, embed, _cand("shogi", "hobby"), Decision("UPDATE", other))
    assert res.suggestion_id is not None and get_fact(conn, other).status == "active"


def test_spurious_user_name_does_not_overwrite_real_name(conn, embed):
    fid = _existing(conn, embed, "arjun", "name")
    rt = FakeRuntime(json_replies=[{"action": "UPDATE", "fact_id": fid}])
    cand = _cand("kabir", "name")
    d = decide(rt, cand, _similar(conn, fid), turn_text="My friend Kabir is 21.")
    assert d.suggest
    res = apply_decision(conn, embed, cand, d)
    assert res.suggestion_id is not None and [f.value for f in list_facts(conn)] == ["arjun"]


def test_grounded_user_name_updates_normally(conn, embed):
    fid = _existing(conn, embed, "arjun", "name")
    rt = FakeRuntime(json_replies=[{"action": "UPDATE", "fact_id": fid}])
    d = decide(rt, _cand("kabir", "name"), _similar(conn, fid), turn_text="Actually, my name is Kabir.")
    assert d == Decision("UPDATE", fid)


def test_spurious_first_user_name_is_a_suggestion(conn, embed):
    d = decide(FakeRuntime(), _cand("kabir", "name"), [], turn_text="Kabir said hi.")
    assert d.suggest
    res = apply_decision(conn, embed, _cand("kabir", "name"), d)
    assert res.suggestion_id is not None and list_facts(conn) == []


def test_ended_candidate_is_never_written(conn, embed):
    for d in (Decision("ADD", None), Decision("UPDATE", _existing(conn, embed, "vegan", "diet"))):
        assert apply_decision(conn, embed, _ended(), d).action == "NOOP"
    assert [f.value for f in list_facts(conn)] == ["vegan"]
