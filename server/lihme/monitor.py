"""Read-only live monitor for long runs: GET /status.json and a self-contained GET / page."""

import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lihme.monitor_page import PAGE
from lihme.monitor_tree import connect_ro, read_tree
from lihme.runs import runs_dir

DEFAULT_PORT = 11436
REPO = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = REPO / ".superpowers" / "sdd" / "2026-10-25-lihme-v2" / "progress.md"
EVAL_MD = REPO / "docs" / "eval.md"
_ATTEMPT = re.compile(r"^## (\S+): attempt (\d+)\b[:\s]*(.*)$")
_REPLAY = re.compile(r"^-?\s*Replay:\s*(.+)$")


def _section(fn, *args) -> dict:
    try:
        return fn(*args)
    except (OSError, ValueError, sqlite3.Error) as e:
        return {"unavailable": f"{type(e).__name__}: {e}"}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_ts(text: str | None) -> float | None:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def summarize(detail_json: str) -> str:
    try:
        d = json.loads(detail_json)
    except ValueError:
        return detail_json[:120]
    if not isinstance(d, dict):
        return str(d)[:120]
    for key in ("reason", "error"):
        if d.get(key):
            item = d.get("item")
            extra = f" ({item})" if isinstance(item, (str, int)) else ""
            return (str(d[key]) + extra)[:160]
    return ", ".join(f"{k}={v}" for k, v in d.items() if not isinstance(v, (dict, list)))[:160]


def read_db(db_path: str) -> dict:
    conn = connect_ro(db_path)
    try:
        one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
        facts = [dict(r) for r in conn.execute(
            "SELECT entity, attribute, value, statement FROM facts WHERE status='active' "
            "ORDER BY id DESC LIMIT 15")]
        activity = [{"kind": r["kind"], "at": r["at"], "summary": summarize(r["detail_json"])}
                    for r in conn.execute("SELECT kind, at, detail_json FROM activity_log "
                                          "ORDER BY id DESC LIMIT 20")]
        return {
            "turns_total": one("SELECT COUNT(*) FROM turns WHERE role='user'"),
            "turns_done": one("SELECT COUNT(*) FROM turns t JOIN sessions s ON s.id=t.session_id "
                              "WHERE t.role='user' AND t.id <= s.consolidated_through_turn_id"),
            "sessions_total": one("SELECT COUNT(*) FROM sessions"),
            "sessions_done": one(
                "SELECT COUNT(*) FROM sessions s WHERE s.consolidated_through_turn_id IS NOT NULL "
                "AND s.consolidated_through_turn_id >= (SELECT MAX(id) FROM turns WHERE session_id=s.id)"),
            "facts_active": one("SELECT COUNT(*) FROM facts WHERE status='active'"),
            "facts": facts, "activity": activity,
            "candidates": {r[0]: r[1] for r in conn.execute(
                "SELECT status, COUNT(*) FROM consolidation_candidates GROUP BY status")},
            "by_kind": {r[0]: r[1] for r in conn.execute("SELECT kind, COUNT(*) FROM activity_log GROUP BY kind")},
        }
    finally:
        conn.close()


def timing(manifest: dict, db: dict, now: float) -> dict:
    start, end = _parse_ts(manifest.get("started_at")), _parse_ts(manifest.get("finished_at"))
    if start is None:
        return {}
    elapsed = (end or now) - start
    out = {"elapsed_s": round(elapsed)}
    done, total = db.get("turns_done"), db.get("turns_total")
    if manifest.get("status") == "running" and done and total and elapsed > 0:
        out["turns_per_min"] = round(done / (elapsed / 60), 2)
        out["eta_s"] = round(max(total - done, 0) / done * elapsed)
    return out


def read_history(runs: Path, eval_md: Path) -> dict:
    scores = []
    for p in sorted((runs / "runs").glob("*.json"), reverse=True)[:20]:
        try:
            m = _read_json(p)
        except (OSError, ValueError):
            continue
        r = m.get("report") or {}
        scores.append({"started_at": m.get("started_at"), "status": m.get("status"), "model": m.get("model"),
                       "matched": r.get("matched"), "expected": r.get("expected"),
                       "label_agreement": r.get("label_agreement")})
    try:
        lines = eval_md.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    attempts, cur = [], None
    for line in lines:
        m = _ATTEMPT.match(line)
        if m:
            cur = {"date": m[1], "attempt": int(m[2]), "title": m[3], "replay": None}
            attempts.append(cur)
        elif line.startswith("## "):
            cur = None
        elif cur and cur["replay"] is None and (r := _REPLAY.match(line.strip())):
            cur["replay"] = r[1][:200]
    return {"runs": scores, "attempts": attempts[::-1]}


def read_ledger(path: Path) -> dict:
    return {"lines": path.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]}


def build_status(ledger: Path = DEFAULT_LEDGER, now: float | None = None) -> dict:
    runs = runs_dir()
    manifest = _section(_read_json, runs / "current.json")
    out = {"manifest": manifest, "db": {"unavailable": "no run manifest"}}
    if "unavailable" not in manifest and manifest.get("db_path"):
        out["db"] = _section(read_db, manifest["db_path"])
        out["timing"] = timing(manifest, out["db"], now or time.time())
    out["history"] = _section(read_history, runs, EVAL_MD)
    out["ledger"] = _section(read_ledger, ledger)
    return out


def build_tree() -> dict:
    manifest = _section(_read_json, runs_dir() / "current.json")
    if "unavailable" in manifest or not manifest.get("db_path"):
        return {"unavailable": "no run manifest"}
    return _section(read_tree, manifest["db_path"])


def make_server(port: int = DEFAULT_PORT, ledger: Path = DEFAULT_LEDGER) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/status.json":
                body, ctype = json.dumps(build_status(ledger)).encode(), "application/json"
            elif path == "/tree.json":
                body, ctype = json.dumps(build_tree()).encode(), "application/json"
            elif path == "/":
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(port: int = DEFAULT_PORT, ledger: Path = DEFAULT_LEDGER) -> None:
    server = make_server(port, ledger)
    print(f"lihme monitor: http://127.0.0.1:{server.server_address[1]}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
