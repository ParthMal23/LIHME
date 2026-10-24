"""Database backups via VACUUM INTO, with simple rotation."""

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
