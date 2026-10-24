from lihme.store.facts import add_fact
from lihme.store.models import FactInput
from lihme.store.topics import get_or_create_path, move_fact, topic_tree


def test_topic_path_reuse(conn):
    a = get_or_create_path(conn, ["Education", "University"])
    assert get_or_create_path(conn, ["Education", "University"]) == a
    labels = [r[0] for r in conn.execute("SELECT label FROM topics ORDER BY id")]
    assert labels == ["education", "university"]
    assert get_or_create_path(conn, ["  My Hobbies!! "]) != a


def test_tree_and_move(conn, embed):
    t = get_or_create_path(conn, ["a", "b"])
    f = add_fact(conn, embed, FactInput("u", "x", "y", "text", "u x y", 0.5), [], "user")
    move_fact(conn, f, t)
    root = topic_tree(conn)[0]
    assert root.topic.label == "a" and root.children[0].fact_count == 1
