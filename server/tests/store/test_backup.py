import os
import sqlite3
import subprocess
import sys

import pytest

from lihme.cli import main
from lihme.store.backup import backup, restore
from lihme.store.db import connect, migrate, transaction
from lihme.store.facts import add_fact, delete_fact, get_fact, list_facts
from lihme.store.models import FactInput


def _fi(value="Pune"):
    return FactInput("user", "city", value, "text", f"User lives in {value}", 0.5)


def test_backup_restore_roundtrip(conn, embed, tmp_path):
    fid = add_fact(conn, embed, _fi(), [], "user")
    db = tmp_path / "t.db"
    bk = backup(db, tmp_path / "bk", 10)
    delete_fact(conn, fid, redact_sources=False)
    conn.close()
    restore(bk, db)
    c2 = connect(db)
    assert get_fact(c2, fid).value == "Pune"
    assert c2.execute("SELECT 1 FROM fact_vec WHERE fact_id=?", (fid,)).fetchone()


def test_restore_refuses_while_serving(conn, embed, tmp_path):
    db = tmp_path / "t.db"
    bk = backup(db, tmp_path / "bk", 10)
    (tmp_path / "serve.lock").write_text(str(os.getpid()))
    with pytest.raises(RuntimeError, match="serve.lock"):
        restore(bk, db)


def test_restore_proceeds_past_stale_lock(conn, embed, tmp_path, caplog):
    db = tmp_path / "t.db"
    bk = backup(db, tmp_path / "bk", 10)
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    (tmp_path / "serve.lock").write_text(str(proc.pid))
    conn.close()
    restore(bk, db)
    assert "stale" in caplog.text


def test_restore_checks_explicit_lock_path(conn, embed, tmp_path):
    db = tmp_path / "t.db"
    bk = backup(db, tmp_path / "bk", 10)
    lock = tmp_path / "elsewhere" / "serve.lock"
    lock.parent.mkdir()
    lock.write_text(str(os.getpid()))
    with pytest.raises(RuntimeError, match="serve.lock"):
        restore(bk, db, lock)


def test_restore_rejects_invalid_backup_and_keeps_db(conn, embed, tmp_path):
    fid = add_fact(conn, embed, _fi(), [], "user")
    db = tmp_path / "t.db"
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not a database at all")
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    for bad in (junk, empty):
        with pytest.raises(ValueError):
            restore(bad, db)
    assert get_fact(conn, fid).value == "Pune"


def test_restore_removes_stale_wal(conn, embed, tmp_path):
    db = tmp_path / "t.db"
    bk = backup(db, tmp_path / "bk", 10)
    fid = add_fact(conn, embed, _fi("Late"), [], "user")  # lands in WAL
    assert (tmp_path / "t.db-wal").exists()
    conn.close()
    restore(bk, db)
    c2 = connect(db)
    assert list_facts(c2) == []
    assert fid not in [f.id for f in list_facts(c2, status="retired")]


def test_restore_failed_replace_leaves_db_and_wal(conn, embed, tmp_path, monkeypatch):
    import os

    db = tmp_path / "t.db"
    bk = backup(db, tmp_path / "bk", 10)
    fid = add_fact(conn, embed, _fi("Late"), [], "user")  # in WAL
    wal = tmp_path / "t.db-wal"
    wal_size, db_bytes = wal.stat().st_size, db.read_bytes()
    real, n = os.replace, {"n": 0}

    def flaky(a, b):
        n["n"] += 1
        if str(b) == str(db):
            raise OSError("disk says no")
        return real(a, b)

    with monkeypatch.context() as m:
        m.setattr(os, "replace", flaky)
        with pytest.raises(OSError):
            restore(bk, db)
    assert db.read_bytes() == db_bytes and wal.stat().st_size == wal_size
    assert not list(tmp_path.glob("*.restore*"))
    assert get_fact(conn, fid).value == "Late"


def test_crash_mid_write_rolls_back(conn, embed):
    def boom(_texts):
        raise RuntimeError("embed down")

    with pytest.raises(RuntimeError):
        add_fact(conn, boom, _fi(), [], "user")
    assert conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM fact_vec").fetchone()[0] == 0


def test_transaction_rolls_back_when_commit_fails(tmp_path):
    c = connect(tmp_path / "t.db")
    migrate(c, None)
    c.execute("INSERT INTO sessions(key, client) VALUES ('s', 'c')")
    with pytest.raises(sqlite3.IntegrityError):
        with transaction(c):
            c.execute("PRAGMA defer_foreign_keys=ON")
            c.execute("INSERT INTO turns(session_id, role, content, created_at, source) "
                      "VALUES (999, 'user', 'x', 'now', 'chat')")
    assert not c.in_transaction


def test_cli_backup_and_restore(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LIHME_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("LIHME_CONFIG", raising=False)
    from lihme.config import load_settings

    s = load_settings()
    c = connect(s.db_path)
    migrate(c, None)
    c.close()
    assert main(["backup"]) == 0
    out = capsys.readouterr().out.strip()
    assert out.endswith(".db")
    (s.data_dir / "serve.lock").write_text(str(os.getpid()))
    assert main(["restore", out]) == 1
    assert "serve.lock" in capsys.readouterr().err
    (s.data_dir / "serve.lock").unlink()
    assert main(["restore", out]) == 0
