"""Database backups via VACUUM INTO, with simple rotation."""

import os
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path


def backup(db_path: Path, backups_dir: Path, keep: int) -> Path:
    """Write a consistent copy of db_path into backups_dir; keep the newest `keep`."""
    backups_dir.mkdir(parents=True, exist_ok=True)
    stem = f"lihme-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    same = [f.stem for f in backups_dir.glob(f"{stem}*.db")]
    if not same:
        target = backups_dir / f"{stem}.db"
    else:
        # never reuse a rotated-away name; underscore sorts after the dot, padding keeps order
        last = max((int(n.split("_")[1]) if "_" in n else 0) for n in same)
        target = backups_dir / f"{stem}_{last + 1:03d}.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("VACUUM INTO ?", (str(target),))
    finally:
        conn.close()
    existing = sorted(backups_dir.glob("lihme-*.db"))
    for old in existing[: max(len(existing) - keep, 0)]:
        old.unlink()
    return target


def restore(backup_path: Path, db_path: Path, lock_path: Path | None = None) -> None:
    """Replace db_path with a validated copy of backup_path (server must be stopped).

    lock_path is the server's serve.lock (data_dir/serve.lock); defaults beside db_path."""
    if (lock_path or db_path.parent / "serve.lock").exists():
        raise RuntimeError("serve.lock exists: stop the server before restoring")
    try:
        probe = sqlite3.connect(f"file:{backup_path.as_posix()}?mode=ro", uri=True)
        try:
            probe.execute("SELECT MAX(version) FROM schema_version").fetchone()
        finally:
            probe.close()
    except sqlite3.Error as e:
        raise ValueError(f"{backup_path} is not a valid LIHME backup: {e}") from e
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_name(db_path.name + ".restore.tmp")
    aside: list[tuple[Path, Path]] = []
    try:
        shutil.copyfile(backup_path, tmp)
        for suffix in ("-wal", "-shm"):  # a stale WAL would replay onto the restored file
            live = Path(str(db_path) + suffix)
            if live.exists():
                moved = live.with_name(live.name + ".restore-old")
                os.replace(live, moved)
                aside.append((live, moved))
        os.replace(tmp, db_path)
    except BaseException:
        for live, moved in aside:
            os.replace(moved, live)
        tmp.unlink(missing_ok=True)
        raise
    for _, moved in aside:
        moved.unlink(missing_ok=True)
