"""Run manifest: runs_dir/current.json while a long run is going, runs/<started_at>.json history."""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)
KEEP = 20


def runs_dir() -> Path:
    return Path(os.environ.get("LIHME_RUNS_DIR") or Path.home() / ".lihme" / "runs")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def start_run(kind: str, db_path: Path, seed_dir: Path, model: str) -> dict:
    """Write current.json; returns the manifest (empty-safe: errors are logged, never raised)."""
    manifest = {"kind": kind, "started_at": _now(), "db_path": str(db_path), "seed_dir": str(seed_dir),
                "model": model, "status": "running", "pid": os.getpid()}
    try:
        d = runs_dir()
        d.mkdir(parents=True, exist_ok=True)
        _write(d / "current.json", manifest)
    except OSError as e:
        log.warning("could not write run manifest: %s", e)
    return manifest


def finish_run(manifest: dict, status: str, report=None) -> dict:
    """Update current.json in place, archive a copy, and prune history to the last KEEP."""
    done = {**manifest, "status": status, "finished_at": _now()}
    if report is not None:
        done["report"] = {"matched": report.matched, "expected": report.expected,
                          "label_agreement": report.label_agreement,
                          "missing": list(report.missing), "extra": list(report.extra)}
    try:
        d = runs_dir()
        d.mkdir(parents=True, exist_ok=True)
        _write(d / "current.json", done)
        hist = d / "runs"
        hist.mkdir(exist_ok=True)
        _write(hist / (manifest["started_at"].replace(":", "-") + ".json"), done)
        for old in sorted(hist.glob("*.json"))[:-KEEP]:
            old.unlink(missing_ok=True)
    except OSError as e:
        log.warning("could not update run manifest: %s", e)
    return done
