import time

from lihme.consolidate.scheduler import IdleScheduler


def test_scheduler_runs_after_idle():
    calls = []
    s = IdleScheduler(0.1, lambda: calls.append(1))
    s.touch()
    time.sleep(0.3)
    s.stop()
    assert calls == [1]


def test_touch_defers_and_no_work_skips():
    calls = []
    s = IdleScheduler(0.2, lambda: calls.append(1), has_work=lambda: False)
    s.touch()
    time.sleep(0.4)
    s.stop()
    assert calls == []


def test_stop_is_prompt():
    s = IdleScheduler(3600, lambda: None)
    t0 = time.monotonic()
    s.stop()
    assert time.monotonic() - t0 < 1


def test_cli_consolidate_runs_once(tmp_path, monkeypatch, capsys):
    from lihme.cli import main
    monkeypatch.setenv("LIHME_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LIHME_DB", str(tmp_path / "c.db"))
    monkeypatch.setenv("LIHME_RUNTIME", "fake")
    from lihme.store.db import connect, migrate
    c = connect(tmp_path / "c.db")
    migrate(c, None)
    c.close()
    assert main(["consolidate"]) == 0
    assert "sessions=0" in capsys.readouterr().out
