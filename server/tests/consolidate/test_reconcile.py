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


@pytest.mark.parametrize("reply", [{"action": "UPDATE", "fact_id": 999},
                                   {"action": "RETIRE", "fact_id": 999}])
def test_unknown_id_coerced_to_add(conn, embed, reply):
    fid = _existing(conn, embed, attribute="hobby", value="chess")
    rt = FakeRuntime(json_replies=[reply])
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


def test_no_same_key_fact_adds_without_llm(conn, embed):
    fid = _existing(conn, embed, attribute="hobby", value="chess")
    rt = FakeRuntime()
    assert decide(rt, _cand("tea", "drink"), _similar(conn, fid), cancel=None) == Decision("ADD", None)
    assert rt.calls == []


def test_llm_sees_only_same_key_facts(conn, embed):
    a = _existing(conn, embed, attribute="hobby", value="chess")
    b = _existing(conn, embed, attribute="drink", value="tea")
    rt = FakeRuntime(json_replies=[{"action": "ADD", "fact_id": None}])
    decide(rt, _cand("go", "hobby"), [get_fact(conn, a), get_fact(conn, b)], cancel=None)
    prompt = rt.calls[0][1][0][1].content
    assert f"[{a}]" in prompt and f"[{b}]" not in prompt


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
