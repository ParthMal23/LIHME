import pytest

from lihme.store.facts import (add_fact, delete_fact, get_fact, history, list_facts,
                               mark_recalled, retire_fact, similar_facts, supersede_fact)
from lihme.store.models import FactInput
from lihme.store.turns import append_turn, get_turn


def _fi(entity, attribute, value, statement=None):
    return FactInput(entity, attribute, value, "text", statement or f"{entity} {attribute} {value}", 0.5)


def test_supersede_keeps_history(conn, embed):
    old = add_fact(conn, embed, _fi("user", "city", "Indore", "User lives in Indore"), [], "user")
    new = supersede_fact(conn, embed, old, _fi("user", "city", "Pune", "User lives in Pune"), [], "user")
    assert [f.value for f in list_facts(conn)] == ["Pune"]
    h = history(conn, new)
    assert [f.value for f in h] == ["Pune", "Indore"]
    assert h[1].status == "retired" and h[1].valid_to and h[0].supersedes_id == old
    assert conn.execute("SELECT 1 FROM fact_vec WHERE fact_id=?", (old,)).fetchone()


def test_delete_fact_purges_vector_and_redacts(conn, embed):
    t = append_turn(conn, embed, 1, "user", "I live in Quokkaville")
    f = add_fact(conn, embed, _fi("user", "city", "Quokkaville"), [t], "user")
    delete_fact(conn, f, redact_sources=True)
    assert not conn.execute("SELECT 1 FROM fact_vec WHERE fact_id=?", (f,)).fetchone()
    assert get_turn(conn, t).content == "[removed]"
    assert not conn.execute("SELECT 1 FROM turns_fts WHERE turns_fts MATCH 'quokkaville'").fetchone()
    assert not conn.execute("SELECT 1 FROM facts_fts WHERE facts_fts MATCH 'quokkaville'").fetchone()
    g = get_fact(conn, f)
    assert g.status == "deleted" and g.statement == "" and g.value == ""


def test_delete_keeps_turn_cited_by_other_fact(conn, embed):
    t = append_turn(conn, embed, 1, "user", "I am Pat and live in Pune")
    a = add_fact(conn, embed, _fi("user", "name", "Pat"), [t], "user")
    add_fact(conn, embed, _fi("user", "city", "Pune"), [t], "user")
    delete_fact(conn, a, redact_sources=True)
    assert get_turn(conn, t).content != "[removed]"


def test_similar_facts_prefers_same_attribute(conn, embed):
    add_fact(conn, embed, _fi("user", "pet", "dog", "User has a dog"), [], "user")
    c = add_fact(conn, embed, _fi("user", "city", "Pune", "User lives in Pune"), [], "user")
    add_fact(conn, embed, _fi("user", "job", "engineer", "User is an engineer"), [], "user")
    q = embed(["where does the user live"])[0]
    out = similar_facts(conn, q, entity="user", attribute="city", k=3)
    assert out[0].id == c and len(out) == 3 and len({f.id for f in out}) == 3


def test_similar_facts_active_only(conn, embed):
    a = add_fact(conn, embed, _fi("user", "city", "Pune", "User lives in Pune"), [], "user")
    retire_fact(conn, a)
    assert similar_facts(conn, embed(["Pune"])[0], entity="user", attribute="city") == []


def test_validation_and_recall(conn, embed):
    with pytest.raises(ValueError):
        add_fact(conn, embed, _fi("u", "a", "v"), [], "robot")
    with pytest.raises(ValueError):
        list_facts(conn, status="bogus")
    f = add_fact(conn, embed, _fi("u", "a", "v"), [], "mcp")
    mark_recalled(conn, [f])
    assert get_fact(conn, f).last_recalled_at


def test_supersede_inherits_topic_when_none(conn, embed):
    from lihme.store.topics import get_or_create_path

    tid = get_or_create_path(conn, ["life", "places"])
    old = add_fact(conn, embed, FactInput("user", "city", "Indore", "text", "In Indore", 0.5,
                                          topic_id=tid), [], "user")
    new = supersede_fact(conn, embed, old, _fi("user", "city", "Pune"), [], "user")
    assert get_fact(conn, new).topic_id == tid


def test_nearest_of_entity_ranks_one_entity_by_distance(conn, embed):
    from lihme.store.facts import nearest_of_entity
    near = add_fact(conn, embed, _fi("user", "home_city", "Pune", "User lives in Pune"), [], "user")
    far = add_fact(conn, embed, _fi("user", "pet", "dog", "User has a dog"), [], "user")
    add_fact(conn, embed, _fi("friend:kabir", "city", "Pune", "User lives in Pune"), [], "user")
    gone = add_fact(conn, embed, _fi("user", "town", "Pune", "User lives in Pune"), [], "user")
    retire_fact(conn, gone)
    out = nearest_of_entity(conn, embed(["User lives in Pune"])[0], "user", k=5)
    assert [f.id for f in out] == [near, far]
    assert len(nearest_of_entity(conn, embed(["x"])[0], "user", k=1)) == 1
