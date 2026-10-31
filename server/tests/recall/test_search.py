import statistics
from pathlib import Path

import pytest

from lihme.recall.search import is_past_query, recall
from lihme.runtime.fake import FakeRuntime
from lihme.seed import load_seed_direct
from lihme.store.db import connect, migrate
from lihme.store.facts import add_fact, delete_fact, get_fact
from lihme.store.models import FactInput
from lihme.store.turns import append_turn

SEED = Path(__file__).resolve().parents[3] / "seed" / "aarav"
RT = FakeRuntime()


def _doc(texts):
    return RT.embed(texts, "document")


def _q(text):
    return RT.embed([text], "query")[0]


def _run(conn, query, **kw):
    args = dict(embed_query=_q, count_tokens=RT.count_tokens, max_facts=8, max_turns=3,
                token_budget=600, exclude_session_id=None)
    args.update(kw)
    return recall(conn, query, **args)


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    conn = connect(tmp_path_factory.mktemp("recall") / "seed.db")
    migrate(conn, None)
    load_seed_direct(conn, _doc, SEED)
    return conn


def _statements(res):
    return [f.fact.statement for f in res.facts]


def test_is_past_query():
    assert is_past_query("where did I live before")
    assert is_past_query("My old city")
    assert not is_past_query("where do I live now")


def test_recall_finds_current_city(seeded):
    res = _run(seeded, "where do I live now")
    st = _statements(res)
    assert "Aarav lives in Pune, in a flat near campus." in st
    assert "Aarav currently lives in Indore." not in st


def test_recall_includes_retired_for_past_query(seeded):
    res = _run(seeded, "where did I live before")
    assert "Aarav currently lives in Indore." in _statements(res)


def test_recall_abbreviation_expands(seeded):
    res = _run(seeded, "what is my cgpa")
    assert "Aarav's CGPA is 8.4." in _statements(res)
    assert "Aarav's CGPA is 8.1." not in _statements(res)


def test_recall_never_returns_deleted(tmp_path):
    conn = connect(tmp_path / "d.db")
    migrate(conn, None)
    fi = FactInput("user", "pet", "axolotl", "text", "The user owns an axolotl named Bubbles.", 0.5)
    fid = add_fact(conn, _doc, fi, [], "user")
    assert _run(conn, "axolotl pet").facts
    delete_fact(conn, fid, redact_sources=False)
    assert _run(conn, "axolotl pet").facts == ()
    assert get_fact(conn, fid).status == "deleted"


def test_recall_respects_budget(seeded):
    res = _run(seeded, "tell me about Aarav university cgpa city", token_budget=20)
    total = sum(RT.count_tokens(f.fact.statement) for f in res.facts)
    total += sum(RT.count_tokens(t.turn.content) for t in res.turns)
    assert 0 < total <= 20


def test_recall_excludes_current_session_turns(seeded):
    res = _run(seeded, "Pune university", max_turns=10)
    assert res.turns
    sid = res.turns[0].turn.session_id
    res2 = _run(seeded, "Pune university", max_turns=10, exclude_session_id=sid)
    assert all(t.turn.session_id != sid for t in res2.turns)


def test_recall_skips_redacted_turns(tmp_path):
    from lihme.store.turns import redact_turn
    conn = connect(tmp_path / "r.db")
    migrate(conn, None)
    sid = conn.execute("INSERT INTO sessions(key, client, started_at, last_seen_at) "
                       "VALUES ('k','c','2026-01-01T00:00:00+00:00','2026-01-01T00:00:00+00:00')").lastrowid
    tid = append_turn(conn, _doc, sid, "user", "I keep a secret about zebras")
    assert _run(conn, "zebras secret").turns
    redact_turn(conn, tid)
    assert _run(conn, "zebras secret").turns == ()


@pytest.mark.parametrize("q", ['"', 'a "b" *', "city:pune", "(foo", "NEAR(a b)", "x AND OR NOT", "'"])
def test_recall_hostile_queries_do_not_raise(seeded, q):
    _run(seeded, q)


def test_recall_empty_tokens_falls_back_to_vector(seeded):
    assert _run(seeded, "what is my").took_ms >= 0


def test_recall_marks_recalled_only_returned(tmp_path):
    conn = connect(tmp_path / "m.db")
    migrate(conn, None)
    a = add_fact(conn, _doc, FactInput("user", "pet", "cat", "text", "The user has a cat.", 0.5), [], "user")
    b = add_fact(conn, _doc, FactInput("user", "car", "van", "text", "The user drives a van.", 0.5), [], "user")
    res = _run(conn, "cat", max_facts=1)
    assert [f.fact.id for f in res.facts] == [a]
    assert get_fact(conn, a).last_recalled_at is not None
    assert get_fact(conn, b).last_recalled_at is None


def test_recall_latency(seeded):
    queries = ["where do I live now", "what is my cgpa", "where did I live before",
               "which university do I attend", "what is my name", "how old am I",
               "what are my hobbies", "who is my best friend", "what do I study",
               "my favourite food"] * 5
    times = [_run(seeded, q).took_ms for q in queries]
    times.sort()
    p50, p95 = statistics.median(times), times[int(len(times) * 0.95) - 1]
    print(f"recall p50={p50:.1f}ms p95={p95:.1f}ms")
    assert p95 < 150


@pytest.mark.parametrize("value, statement, query", [
    ("पुणे", "The user lives in पुणे.", "पुणे"),
    ("zoë", "The user's sister is called Zoë.", "Zoë"),
    ("são_paulo", "The user grew up in São Paulo.", "São Paulo"),
])
def test_recall_finds_non_ascii_values(tmp_path, value, statement, query):
    conn = connect(tmp_path / "u.db")
    migrate(conn, None)
    add_fact(conn, _doc, FactInput("user", "note", value, "text", statement, 0.5), [], "user")
    assert _statements(_run(conn, query)) == [statement]
