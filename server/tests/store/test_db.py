import sqlite3

from lihme.store import db as db_mod
from lihme.store.backup import backup
from lihme.store.db import connect, migrate

TABLES = {
    "sessions", "turns", "facts", "fact_sources", "topics", "profile_versions",
    "kv_cache", "embeddings_meta", "kv_chunks", "suggestions", "activity_log",
    "consolidation_candidates", "facts_fts", "turns_fts", "fact_vec", "turn_vec",
    "schema_version",
}


def _names(conn):
    return {r["name"] for r in conn.execute("SELECT name FROM sqlite_master")}


def test_migrate_creates_tables(tmp_path):
    conn = connect(tmp_path / "t.db")
    assert migrate(conn, tmp_path / "bk") == 2
    assert TABLES <= _names(conn)
    metas = {r["table_name"] for r in conn.execute("SELECT table_name FROM embeddings_meta")}
    assert metas == {"fact_vec", "turn_vec"}


def test_migrate_is_idempotent(tmp_path):
    conn = connect(tmp_path / "t.db")
    bk = tmp_path / "bk"
    assert migrate(conn, bk) == 2
    conn.execute("INSERT INTO sessions(key, client) VALUES ('k', 'c')")
    conn.commit()
    assert migrate(conn, bk) == 2
    assert not bk.exists() or not list(bk.glob("lihme-*.db"))


def test_wal_and_fk(tmp_path):
    conn = connect(tmp_path / "t.db")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_fts_trigger_syncs(tmp_path):
    conn = connect(tmp_path / "t.db")
    migrate(conn, None)
    conn.execute(
        "INSERT INTO facts(entity, attribute, value, statement, created_by) "
        "VALUES ('user','city','Pune','User lives in Pune','user')"
    )
    assert conn.execute("SELECT rowid FROM facts_fts WHERE facts_fts MATCH 'pune'").fetchone()
    conn.execute("UPDATE facts SET statement='User lives in Delhi', value='Delhi'")
    assert not conn.execute("SELECT 1 FROM facts_fts WHERE facts_fts MATCH 'pune'").fetchone()
    assert conn.execute("SELECT 1 FROM facts_fts WHERE facts_fts MATCH 'delhi'").fetchone()
    conn.execute("DELETE FROM facts")
    assert not conn.execute("SELECT 1 FROM facts_fts WHERE facts_fts MATCH 'delhi'").fetchone()


def test_backup_taken_before_pending_migration_with_data(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    conn = connect(db)
    migrate(conn, None)
    conn.execute("INSERT INTO sessions(key, client) VALUES ('k', 'c')")
    conn.commit()
    bk = tmp_path / "bk"
    real = db_mod._migrations()
    monkeypatch.setattr(db_mod, "_migrations", lambda: [*real, (3, "CREATE TABLE extra (a INTEGER);")])
    assert migrate(conn, bk) == 3
    assert len(list(bk.glob("lihme-*.db"))) == 1


def test_backup_rotation(tmp_path):
    db = tmp_path / "t.db"
    conn = connect(db)
    migrate(conn, None)
    conn.close()
    bk = tmp_path / "bk"
    made = [backup(db, bk, keep=10) for _ in range(12)]
    left = sorted(p.name for p in bk.glob("lihme-*.db"))
    assert len(left) == 10
    assert left == sorted(p.name for p in made)[2:]
    assert sqlite3.connect(made[-1]).execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def _add_fact(conn, statement):
    conn.execute(
        "INSERT INTO facts(entity, attribute, value, statement, created_by) "
        "VALUES ('user','project','PantryPal',?,'user')", (statement,))
    conn.commit()


def test_fts_is_stemmed(tmp_path):
    conn = connect(tmp_path / "t.db")
    migrate(conn, None)
    _add_fact(conn, "Aarav has a side project")
    assert conn.execute("""SELECT 1 FROM facts_fts WHERE facts_fts MATCH '"projects"'""").fetchone()


def test_porter_migration_backs_up_and_keeps_fts_rows(tmp_path, monkeypatch):
    db = tmp_path / "t.db"
    conn = connect(db)
    real = db_mod._migrations()
    monkeypatch.setattr(db_mod, "_migrations", lambda: real[:1])
    assert migrate(conn, None) == 1  # v1-schema database
    _add_fact(conn, "Aarav plays cricket")
    assert not conn.execute("""SELECT 1 FROM facts_fts WHERE facts_fts MATCH '"play"'""").fetchone()
    monkeypatch.setattr(db_mod, "_migrations", lambda: real)
    bk = tmp_path / "bk"
    assert migrate(conn, bk) == 2
    assert len(list(bk.glob("lihme-*.db"))) == 1
    for term in ('"cricket"', '"play"'):  # old row survives; stemming now applies to it
        assert conn.execute("SELECT 1 FROM facts_fts WHERE facts_fts MATCH ?", (term,)).fetchone()
