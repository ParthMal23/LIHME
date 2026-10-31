import json
import threading
import urllib.error
import urllib.request

import pytest

from lihme import monitor
from lihme.store.db import connect, migrate


def get(srv, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}{path}", timeout=5) as r:
        return r.status, r.headers["Content-Type"], r.read().decode()


def start(ledger):
    srv = monitor.make_server(0, ledger)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("LIHME_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(monitor, "EVAL_MD", tmp_path / "none.md")
    (tmp_path / "runs").mkdir()
    return tmp_path / "runs"


@pytest.fixture
def server(tmp_path):
    srv = start(tmp_path / "no-ledger.md")
    yield srv
    srv.shutdown()
    srv.server_close()


def seeded_db(path):
    conn = connect(path)
    migrate(conn, None)
    for k in ("a", "b"):
        conn.execute("INSERT INTO sessions(key, client) VALUES (?, 'x')", (k,))
    for sid, role in ((1, "user"), (1, "assistant"), (1, "user"), (2, "user"), (2, "user")):
        conn.execute("INSERT INTO turns(session_id, role, content) VALUES (?,?,?)", (sid, role, "hi"))
    conn.execute("UPDATE sessions SET consolidated_through_turn_id=3 WHERE id=1")
    conn.execute("UPDATE sessions SET consolidated_through_turn_id=4 WHERE id=2")
    conn.execute("INSERT INTO facts(entity, attribute, value, statement, created_by) VALUES ('user','city','Pune','Lives in Pune','consolidator')")
    conn.execute("INSERT INTO activity_log(kind, detail_json) VALUES ('extract.drop', ?)",
                 (json.dumps({"reason": "ungrounded", "item": "x"}),))
    conn.execute("INSERT INTO activity_log(kind, detail_json) VALUES ('reconcile.add', '{\"action\": \"ADD\"}')")
    conn.commit()
    conn.close()


def test_status_with_db(runs, tmp_path):
    db = tmp_path / "m.db"
    seeded_db(db)
    (runs / "current.json").write_text(json.dumps({
        "kind": "seed_replay", "started_at": "2026-10-31T00:00:00Z", "db_path": str(db),
        "model": "m.gguf", "status": "running"}))
    (tmp_path / "ledger.md").write_text("\n".join(f"line{i}" for i in range(30)))
    srv = start(tmp_path / "ledger.md")
    try:
        status, ctype, body = get(srv, "/status.json")
    finally:
        srv.shutdown()
        srv.server_close()
    d = json.loads(body)
    assert status == 200 and ctype == "application/json"
    assert (d["db"]["turns_total"], d["db"]["turns_done"]) == (4, 3)
    assert (d["db"]["sessions_total"], d["db"]["sessions_done"]) == (2, 1)
    assert d["db"]["facts_active"] == 1 and d["db"]["facts"][0]["value"] == "Pune"
    assert d["db"]["activity"][1]["summary"] == "ungrounded (x)"
    assert d["db"]["by_kind"]["extract.drop"] == 1
    assert d["timing"]["elapsed_s"] > 0 and d["timing"]["eta_s"] >= 0
    assert d["ledger"]["lines"][-1] == "line29" and len(d["ledger"]["lines"]) == 15


def test_status_missing_everything(runs, server):
    status, _, body = get(server, "/status.json")
    d = json.loads(body)
    assert status == 200
    assert "unavailable" in d["manifest"] and "unavailable" in d["db"] and "unavailable" in d["ledger"]
    assert d["history"]["runs"] == [] and d["history"]["attempts"] == []


def test_status_db_missing_file(runs, server, tmp_path):
    (runs / "current.json").write_text(json.dumps({"db_path": str(tmp_path / "gone.db"), "status": "running"}))
    assert "unavailable" in json.loads(get(server, "/status.json")[2])["db"]


def test_history_from_runs_and_eval_md(runs, tmp_path):
    (runs / "runs").mkdir()
    (runs / "runs" / "2026-10-30T00-00-00Z.json").write_text(json.dumps(
        {"started_at": "2026-10-30T00:00:00Z", "status": "done", "model": "m",
         "report": {"matched": 12, "expected": 35, "label_agreement": 6}}))
    md = tmp_path / "eval.md"
    md.write_text("## 2026-10-31: attempt 9: general extraction\n\ntext\n- Replay: 12/35 (34%)\n\n## other\n")
    h = monitor.read_history(runs, md)
    assert h["runs"][0]["matched"] == 12
    assert h["attempts"][0]["attempt"] == 9 and h["attempts"][0]["replay"] == "12/35 (34%)"


def test_page_polls(server):
    status, ctype, body = get(server, "/")
    assert status == 200 and ctype.startswith("text/html")
    assert "setInterval(tick,3000)" in body and "/status.json" in body and "innerHTML" not in body


def test_unknown_path_404_and_loopback(server):
    with pytest.raises(urllib.error.HTTPError):
        get(server, "/nope")
    assert server.server_address[0] == "127.0.0.1"
