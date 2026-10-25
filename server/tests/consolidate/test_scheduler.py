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


def test_cli_consolidate_refuses_when_server_running(tmp_path, monkeypatch, capsys):
    import os

    from lihme.cli import main
    monkeypatch.setenv("LIHME_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("LIHME_DB", str(tmp_path / "c.db"))
    monkeypatch.setenv("LIHME_RUNTIME", "fake")
    (tmp_path / "serve.lock").write_text(str(os.getpid()))  # a live pid
    assert main(["consolidate"]) == 1
    assert "server is running" in capsys.readouterr().err


def test_shutdown_cancels_inflight_run(settings):
    import threading

    from fastapi.testclient import TestClient

    from lihme.app import create_app
    from lihme.consolidate.worker import has_work
    from lihme.runtime.base import Cancelled
    from lihme.runtime.fake import FakeRuntime
    from lihme.store.db import connect, migrate
    from lihme.store.turns import append_turn
    import dataclasses

    entered, results = threading.Event(), []

    class Slow(FakeRuntime):
        def complete_json(self, messages, schema, *, max_tokens, cancel=None):
            entered.set()
            cancel.wait(10)
            results.append(cancel.is_set())
            raise Cancelled()

    s = dataclasses.replace(settings, idle_seconds=0)
    c = connect(s.db_path)
    migrate(c, None)
    c.execute("INSERT INTO sessions(key, client) VALUES ('s1', 'test')")
    append_turn(c, lambda t: FakeRuntime().embed(t, "document"), 1, "user", "I play chess on weekends")
    c.close()
    assert has_work(s.db_path)
    t0 = time.monotonic()
    with TestClient(create_app(s, Slow())):
        assert entered.wait(5)
    assert time.monotonic() - t0 < 5 and results == [True]
