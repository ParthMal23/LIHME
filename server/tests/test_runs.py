import json

import pytest

from lihme import replay
from lihme.replay import ReplayReport
from lihme.runs import KEEP, finish_run, start_run


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    monkeypatch.setenv("LIHME_RUNS_DIR", str(tmp_path / "runs"))
    return tmp_path / "runs"


def test_start_then_finish(runs, tmp_path):
    m = start_run("seed_replay", tmp_path / "a.db", tmp_path, "m.gguf")
    cur = json.loads((runs / "current.json").read_text())
    assert cur["status"] == "running" and cur["model"] == "m.gguf" and cur["pid"]
    done = finish_run(m, "done", ReplayReport(3, 5, 2, ("a",), ("b",)))
    cur = json.loads((runs / "current.json").read_text())
    assert cur["status"] == "done" and cur["report"]["matched"] == 3 and cur["finished_at"]
    assert m["status"] == "running" and done is not m  # input not mutated
    assert len(list((runs / "runs").glob("*.json"))) == 1


def test_history_pruned(runs, tmp_path):
    for i in range(KEEP + 3):
        finish_run({"started_at": f"2026-01-{i + 1:02d}T00:00:00Z"}, "failed")
    names = sorted(p.name for p in (runs / "runs").glob("*.json"))
    assert len(names) == KEEP and names[0].startswith("2026-01-04")


def test_oserror_never_breaks(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("LIHME_RUNS_DIR", str(blocker / "sub"))
    m = start_run("seed_replay", tmp_path / "a.db", tmp_path, "m")
    assert finish_run(m, "done")["status"] == "done"


def test_replay_seed_writes_manifest(runs, tmp_path, monkeypatch):
    import lihme.consolidate.worker as worker

    rep = ReplayReport(1, 1, 1, (), ())
    monkeypatch.setattr(replay, "log_sessions", lambda *a, **k: None)
    monkeypatch.setattr(replay, "score_db", lambda *a: rep)
    monkeypatch.setattr(worker, "run_consolidation", lambda *a: None)

    class RT:
        model_id = "fake"
        embed = staticmethod(lambda *a, **k: None)

    assert replay.replay_seed(tmp_path / "x.db", RT(), None, None, tmp_path) is rep
    assert json.loads((runs / "current.json").read_text())["status"] == "done"

    def boom(*a):
        raise RuntimeError("x")

    monkeypatch.setattr(worker, "run_consolidation", boom)
    with pytest.raises(RuntimeError):
        replay.replay_seed(tmp_path / "x.db", RT(), None, None, tmp_path)
    assert json.loads((runs / "current.json").read_text())["status"] == "failed"
