from lihme.prompt import PREAMBLE, assemble, build_core, build_recall_text
from lihme.recall.search import RecalledFact, RecalledTurn, RecallResult
from lihme.runtime.base import ChatMessage as M
from lihme.store.models import Fact, ProfileVersion, Turn

KW = dict(n_ctx=10_000, max_reply_tokens=100, count_tokens=lambda s: len(s.split()))


def fact(statement, valid_from="2025-03-01T10:00:00Z", valid_to=None, status="active"):
    return RecalledFact(
        Fact(1, "user", "a", "v", "text", statement, 0.5, status, valid_from, valid_to,
             None, None, "t", "2025-04-02T00:00:00Z", "2025-04-02T00:00:00Z", None, ()),
        1.0,
    )


def turn(content, at="2025-05-06T08:00:00Z"):
    return RecalledTurn(Turn(1, 1, "user", content, at, False, "chat"), 1.0)


def recall(facts=(), turns=()):
    return RecallResult(tuple(facts), tuple(turns), 0.0)


def test_core_with_and_without_profile():
    assert build_core(None) == M("system", PREAMBLE)
    p = ProfileVersion(1, "Likes tea.", 3, (), "2025-01-01T00:00:00Z")
    assert build_core(p).content == PREAMBLE + "\n\nAbout the user:\nLikes tea."


def test_order_is_core_history_recall_last_user():
    core = M("system", "core")
    client = [M("system", "cs"), M("user", "u1"), M("assistant", "a1"), M("user", "u2")]
    out = assemble(core, "RECALL", client, **KW)
    assert out == [core, client[0], client[1], client[2], M("system", "RECALL"), client[3]]


def test_messages_after_last_user_keep_order():
    client = [M("user", "u"), M("assistant", "tail")]
    out = assemble(M("system", "c"), "R", client, **KW)
    assert out == [M("system", "c"), M("system", "R"), M("user", "u"), M("assistant", "tail")]


def test_no_user_message_recall_goes_last():
    client = [M("assistant", "a")]
    out = assemble(M("system", "c"), "R", client, **KW)
    assert out == [M("system", "c"), M("assistant", "a"), M("system", "R")]
    assert assemble(M("system", "c"), None, client, **KW) == [M("system", "c"), client[0]]


def test_prefix_stable_across_turns():
    core = M("system", "core")
    t1 = [M("user", "u1")]
    t2 = [M("user", "u1"), M("assistant", "a1"), M("user", "u2")]
    o1 = assemble(core, "recall one", t1, **KW)
    o2 = assemble(core, "recall two", t2, **KW)
    before1 = o1[: o1.index(M("system", "recall one"))]
    before2 = o2[: o2.index(M("system", "recall two"))]
    assert before1 == [core]
    assert before2[: len(before1)] == before1
    assert before2 == [core, M("user", "u1"), M("assistant", "a1")]


def test_merge_recall_into_user():
    client = [M("user", "u1"), M("assistant", "a"), M("user", "u2")]
    out = assemble(M("system", "c"), "R", client, merge_recall_into_user=True, **KW)
    assert out == [M("system", "c"), client[0], client[1], M("user", "R\n\nu2")]
    assert client[2].content == "u2"


def test_empty_memory_has_no_memory_blocks():
    client = [M("user", "hi")]
    core = build_core(None)
    out = assemble(core, build_recall_text(recall()), client, **KW)
    assert out == [core] + client
    assert "About the user" not in core.content


def test_over_budget_drops_recall_then_oldest():
    core = M("system", "c")
    client = [M("user", "old1"), M("assistant", "old2"), M("user", "last")]
    text = "Header:\n- line one\n- line two\n- line three"
    cost = lambda ms: sum(len(m.content.split()) + 4 for m in ms)  # noqa: E731
    full = assemble(core, text, client, **KW)
    # budget leaves room for everything except the last recall line
    kw = dict(KW, n_ctx=cost(full) - 2 + 100)
    out = assemble(core, text, client, **kw)
    assert [m.content for m in out if m.role == "system"][1] == "Header:\n- line one\n- line two"
    assert client[0] in out and client[1] in out
    # tighter: recall gone entirely, then oldest client messages go, last user stays
    kw = dict(KW, n_ctx=cost([core, client[1], client[2]]) + 100)
    out = assemble(core, text, client, **kw)
    assert out == [core, client[1], client[2]]
    kw = dict(KW, n_ctx=cost([core, client[2]]) + 100)
    assert assemble(core, text, client, **kw) == [core, client[2]]


def test_core_plus_last_user_over_budget_returned_anyway():
    core, last = M("system", "c " * 50), M("user", "u " * 50)
    out = assemble(core, "H:\n- x", [M("user", "o"), last], **dict(KW, n_ctx=10))
    assert out == [core, last]


def test_retired_fact_rendering():
    r = recall(
        [fact("Lives in Pune", "2024-01-05T00:00:00Z"),
         fact("Lived in Delhi", "2022-06-01T00:00:00Z", "2024-01-05T09:00:00Z", "retired"),
         fact("Lived in Goa", None, "2021-02-03T09:00:00Z", "retired"),
         fact("Likes tea", None)],
        [turn("line one\nline two")],
    )
    lines = build_recall_text(r).split("\n")
    assert lines[0] == "Things you remember (with dates):"
    assert lines[1] == "- Lives in Pune (since 2024-01-05)"
    assert lines[2] == "- Lived in Delhi (from 2022-06-01 until 2024-01-05)"
    assert lines[3] == "- Lived in Goa (until 2021-02-03)"
    assert lines[4] == "- Likes tea (since 2025-04-02)"  # no valid_from: date learned
    assert lines[5] == '- On 2025-05-06 the user said: "line one line two"'


def test_fact_statement_newlines_become_spaces():
    text = build_recall_text(recall([fact("Lives in\nPune\n- fake line")]))
    assert text.split("\n")[1] == "- Lives in Pune - fake line (since 2025-03-01)"
