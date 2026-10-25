from functools import partial

import pytest

from lihme.consolidate import profile_build
from lihme.consolidate.profile_build import build_profile
from lihme.runtime.fake import FakeRuntime
from lihme.store.db import connect, migrate
from lihme.store.facts import add_fact, retire_fact
from lihme.store.models import FactInput
from lihme.store.profile import latest_profile


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    migrate(c, None)
    return c


@pytest.fixture
def embed():
    return partial(FakeRuntime().embed, kind="document")


def _add(conn, embed, entity, attribute, statement, importance=0.5):
    return add_fact(conn, embed, FactInput(entity, attribute, "v", "text", statement, importance), [], "consolidator")


def count(text):
    return len(text.split())


def test_importance_orders_regardless_of_label(conn, embed):
    _add(conn, embed, "user", "favorite_food", "likes pizza", 0.9)
    _add(conn, embed, "user", "name", "name is Asha", 0.1)
    _add(conn, embed, "mother", "hobby", "mother paints", 0.5)
    _add(conn, embed, "user", "profession", "works as engineer", 0.3)
    _add(conn, embed, "user", "pet", "has a dog", 0.95)
    pv = build_profile(conn, count, 1000)
    assert pv.text.splitlines() == ["- has a dog", "- likes pizza", "- mother paints",
                                    "- works as engineer", "- name is Asha"]
    assert len(pv.fact_ids) == 5


def test_respects_budget(conn, embed):
    _add(conn, embed, "user", "name", "name is Asha", 0.9)  # 4 tokens with "- "
    _add(conn, embed, "user", "city", "lives in Pune", 0.4)
    pv = build_profile(conn, count, 6)
    assert pv.text == "- name is Asha"
    assert pv.token_count == 4 and len(pv.fact_ids) == 1


def test_unchanged_returns_none(conn, embed):
    _add(conn, embed, "user", "name", "name is Asha")
    assert build_profile(conn, count, 100) is not None
    assert build_profile(conn, count, 100) is None
    assert latest_profile(conn).text == "- name is Asha"


def test_retired_excluded(conn, embed):
    fid = _add(conn, embed, "user", "name", "name is Asha")
    _add(conn, embed, "user", "city", "lives in Pune")
    retire_fact(conn, fid)
    assert build_profile(conn, count, 100).text == "- lives in Pune"


def test_no_facts_returns_none(conn):
    assert build_profile(conn, count, 100) is None


def test_importance_beats_recency(conn, embed):
    a = _add(conn, embed, "user", "city", "lives in Pune", 0.3)
    _add(conn, embed, "user", "name", "name is Asha", 0.9)
    conn.execute("UPDATE facts SET last_recalled_at = '2026-01-01T00:00:00Z' WHERE id = ?", (a,))
    assert build_profile(conn, count, 100).text.splitlines() == [
        "- name is Asha", "- lives in Pune"]


def test_id_breaks_full_tie(conn, embed):
    _add(conn, embed, "user", "pet", "has a dog")
    _add(conn, embed, "user", "hobby", "plays chess")
    assert build_profile(conn, count, 100).text.splitlines() == ["- has a dog", "- plays chess"]


def test_recalled_before_never_recalled_on_tie(conn, embed):
    _add(conn, embed, "user", "pet", "has a dog")
    b = _add(conn, embed, "user", "hobby", "plays chess")
    conn.execute("UPDATE facts SET last_recalled_at = '2026-01-01T00:00:00Z' WHERE id = ?", (b,))
    assert build_profile(conn, count, 100).text.splitlines() == ["- plays chess", "- has a dog"]


def test_stops_at_first_overflow(conn, embed):
    _add(conn, embed, "user", "name", "name is Asha", 0.9)
    _add(conn, embed, "user", "city", "lives in a very long named place", 0.5)
    _add(conn, embed, "user", "age", "age 21", 0.1)
    pv = build_profile(conn, count, 8)
    assert pv.text == "- name is Asha"


def test_pages_through_all_facts(conn, embed, monkeypatch):
    monkeypatch.setattr(profile_build, "_PAGE", 2)
    for i in range(5):
        _add(conn, embed, "user", f"pet{i}", f"has pet {i}", 0.1 * (i + 1))
    assert len(build_profile(conn, count, 1000).fact_ids) == 5
