import json
import threading
import urllib.request

import pytest

from lihme import monitor
from lihme.store.db import connect, migrate


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("LIHME_RUNS_DIR", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir()
    return tmp_path / "runs"


@pytest.fixture
def get(tmp_path):
    srv = monitor.make_server(0, tmp_path / "none.md")
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def _get(path):
        url = f"http://127.0.0.1:{srv.server_address[1]}{path}"
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.read().decode()

    yield _get
    srv.shutdown()
    srv.server_close()


def tree_db(path):
    conn = connect(path)
    migrate(conn, None)
    conn.execute("INSERT INTO topics(id, parent_id, label) VALUES (1, NULL, 'Personal'), (2, 1, 'Family')")
    ins = ("INSERT INTO facts(id, entity, attribute, value, statement, status, created_by, supersedes_id, topic_id) "
           "VALUES (?,?,?,?,?,?,'consolidator',?,?)")
    conn.execute(ins, (1, "user", "city", "Indore", "s", "retired", None, 1))
    conn.execute(ins, (2, "user", "city", "Pune", "s", "active", 1, 1))
    conn.execute(ins, (3, "mother", "name", "Meera", "s", "active", None, 2))
    conn.execute(ins, (4, "user", "hobby", "chess", "s", "active", None, None))
    conn.commit()
    conn.close()


def test_tree_json(runs, get, tmp_path):
    db = tmp_path / "t.db"
    tree_db(db)
    (runs / "current.json").write_text(json.dumps({"db_path": str(db), "status": "running"}))
    roots = {r["label"]: r for r in json.loads(get("/tree.json"))["roots"]}
    personal = roots["Personal"]
    assert personal["count"] == 2 and personal["children"][0]["label"] == "Family"
    assert personal["children"][0]["count"] == 1
    by_id = {f["id"]: f for f in personal["facts"]}
    assert by_id[1]["status"] == "retired" and by_id[1]["replaced_by"] == 2
    assert by_id[2]["supersedes_id"] == 1 and by_id[2]["replaced_by"] is None
    assert roots["Unfiled"]["count"] == 1 and roots["Unfiled"]["facts"][0]["value"] == "chess"


def test_tree_unavailable(runs, get, tmp_path):
    assert "unavailable" in json.loads(get("/tree.json"))
    (runs / "current.json").write_text(json.dumps({"db_path": str(tmp_path / "gone.db")}))
    assert "unavailable" in json.loads(get("/tree.json"))


def test_page_has_tree_panel(get):
    body = get("/")
    assert "Memory tree" in body and "/tree.json" in body and 'id="showold"' in body
    assert "innerHTML" not in body
