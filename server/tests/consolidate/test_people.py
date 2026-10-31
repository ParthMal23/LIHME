from functools import partial

import pytest

from lihme.consolidate.extract import Candidate
from lihme.consolidate.people import attach_names, attach_person, names_self
from lihme.runtime.fake import FakeRuntime
from lihme.store.db import connect, migrate
from lihme.store.facts import add_fact, retire_fact
from lihme.store.models import FactInput


def _c(entity, attribute, value):
    return Candidate(entity, attribute, value, "text", f"{entity} {attribute} {value}", ("People",),
                     None, 0.5, (1,))


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    migrate(c, None)
    return c


def _add(conn, entity, attribute="name", value="x"):
    embed = partial(FakeRuntime().embed, kind="document")
    return add_fact(conn, embed, FactInput(entity, attribute, value, "text", f"{entity} {value}", 0.5), [],
                    "consolidator")


def test_single_named_relation_attaches_its_facts():
    out = attach_names([_c("friend", "name", "kabir"), _c("friend", "age", "21"), _c("user", "age", "22")])
    assert [c.entity for c in out] == ["friend:kabir", "friend:kabir", "user"]
    assert out[1].topic_path == ("People", "Friend", "Kabir")


def test_two_names_keep_relation_only_facts_bare():
    out = attach_names([_c("friend", "name", "kabir"), _c("friend", "name", "rohan"), _c("friend", "age", "25")])
    assert [c.entity for c in out] == ["friend:kabir", "friend:rohan", "friend"]


def test_model_written_person_key_attaches_bare_facts():
    out = attach_names([_c("sister:diya", "job", "pilot"), _c("sister", "age", "19")])
    assert [c.entity for c in out] == ["sister:diya", "sister:diya"]


def test_relation_only_fact_attaches_to_unique_active_person(conn):
    _add(conn, "friend:kabir")
    assert attach_person(conn, _c("friend", "age", "25")).entity == "friend:kabir"
    assert attach_person(conn, _c("friend", "age", "25")).topic_path == ("People", "Friend", "Kabir")


def test_relation_only_fact_stays_bare_when_ambiguous_or_unknown(conn):
    assert attach_person(conn, _c("friend", "age", "25")).entity == "friend"
    _add(conn, "friend:kabir")
    _add(conn, "friend:rohan")
    _add(conn, "friend_of_mine:x")  # a different relation that shares a prefix
    assert attach_person(conn, _c("friend", "age", "25")).entity == "friend"


def test_retired_person_does_not_count(conn):
    retire_fact(conn, _add(conn, "friend:kabir"))
    _add(conn, "friend:rohan")
    assert attach_person(conn, _c("friend", "age", "25")).entity == "friend:rohan"


def test_user_and_named_candidates_untouched(conn):
    _add(conn, "friend:kabir")
    for c in (_c("user", "age", "25"), _c("friend:rohan", "age", "25")):
        assert attach_person(conn, c) == c


@pytest.mark.parametrize("text, value, ok", [
    ("My name is Kabir Mehta.", "kabir_mehta", True),
    ("Hi, I'm Kabir.", "kabir", True),
    ("I’m Kabir", "kabir", True),
    ("Call me Kabs", "kabs", True),
    ("My friend Kabir is 21.", "kabir", False),
    ("I'm Kabir's roommate.", "kabir", False),
    ("I'm meeting Kabir later.", "kabir", False),
    ("ikabir name is kabir", "kabir", False),
    ("", "kabir", False),
])
def test_names_self_needs_grounded_first_person_phrase(text, value, ok):
    assert names_self(text, value) is ok
