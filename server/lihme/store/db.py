"""SQLite connection and forward-only migrations."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path

import sqlite_vec

from lihme.store.backup import backup

BACKUP_KEEP = 10
_DATA_TABLES = ("sessions", "turns", "facts")


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None: autocommit, so migrate() controls transactions explicitly
    conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _version(conn: sqlite3.Connection) -> int:
    has = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_version'"
    ).fetchone()
    if not has:
        return 0
    return conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version").fetchone()[0]


def _has_data(conn: sqlite3.Connection) -> bool:
    for t in _DATA_TABLES:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t,)
        ).fetchone()
        if exists and conn.execute(f"SELECT 1 FROM {t} LIMIT 1").fetchone():
            return True
    return False


def _migrations() -> list[tuple[int, str]]:
    root = resources.files("lihme.store").joinpath("migrations")
    found = [
        (int(p.name.split("_", 1)[0]), p.read_text(encoding="utf-8"))
        for p in root.iterdir()
        if p.name.endswith(".sql")
    ]
    return sorted(found)


def _statements(script: str):
    """Split a SQL script into statements (triggers contain inner semicolons)."""
    buf = ""
    for line in script.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            yield buf
            buf = ""
    if buf.strip():
        yield buf


def migrate(conn: sqlite3.Connection, backup_dir: Path | None) -> int:
    current = _version(conn)
    pending = [(v, sql) for v, sql in _migrations() if v > current]
    if not pending:
        return current
    if backup_dir is not None and _has_data(conn):
        db_file = conn.execute("PRAGMA database_list").fetchone()["file"]
        backup(Path(db_file), backup_dir, BACKUP_KEEP)
    for version, sql in pending:
        conn.execute("BEGIN")
        try:
            for stmt in _statements(sql):
                conn.execute(stmt)
            conn.execute("INSERT INTO schema_version(version) VALUES (?)", (version,))
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return _version(conn)


def now_iso() -> str:
    """UTC ISO-8601 timestamp, the single source of 'now' for repositories."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def transaction(conn: sqlite3.Connection, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """BEGIN/COMMIT/ROLLBACK on an autocommit connection; joins an open transaction.

    immediate=True takes the write lock up front (BEGIN IMMEDIATE) for read-then-write."""
    if conn.in_transaction:
        yield conn
        return
    conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
