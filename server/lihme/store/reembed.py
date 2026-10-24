"""Re-embed every fact and turn with a new embedding model, atomically."""

from pathlib import Path

import sqlite_vec

from lihme.store.backup import backup
from lihme.store.db import now_iso, transaction
from lihme.store.models import DocEmbedder

BATCH = 32
DIMS = 768

# ponytail: vec0 0.1.9 RENAME leaves shadow tables unrenamed (table breaks), so a
# rename swap is impossible. Instead: DROP + CREATE + bulk INSERT inside one
# transaction (verified to roll back cleanly). Embeddings are computed first, held
# serialized in memory (~3 KB each); upgrade to a staging file if corpora get huge.


def _embed_all(rows, embed: DocEmbedder) -> list[tuple[int, bytes]]:
    out: list[tuple[int, bytes]] = []
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        vecs = embed([r[1] for r in chunk])
        if len(vecs) != len(chunk) or any(len(v) != DIMS for v in vecs):
            raise ValueError(f"embedder must return {DIMS}-dim vectors, one per text")
        out += [(r[0], sqlite_vec.serialize_float32(v)) for r, v in zip(chunk, vecs)]
    return out


def reembed_all(conn, embed: DocEmbedder, model_id: str, backups_dir: Path, keep: int) -> None:
    """Back up, then rebuild both vec tables with `embed`. Assumes the server is
    stopped (no concurrent writers): rows written between the read and the swap are lost."""
    db_file = conn.execute("PRAGMA database_list").fetchone()["file"]
    backup(Path(db_file), backups_dir, keep)  # before computing or BEGIN
    facts = [tuple(r) for r in conn.execute(
        "SELECT id, statement FROM facts WHERE status != 'deleted' ORDER BY id")]
    turns = [tuple(r) for r in conn.execute(
        "SELECT id, content FROM turns WHERE redacted = 0 ORDER BY id")]
    new_facts = _embed_all(facts, embed)  # before BEGIN: a failing embedder changes nothing
    new_turns = _embed_all(turns, embed)
    with transaction(conn):
        for table, key, rows in (("fact_vec", "fact_id", new_facts),
                                 ("turn_vec", "turn_id", new_turns)):
            conn.execute(f"DROP TABLE {table}")
            conn.execute(f"CREATE VIRTUAL TABLE {table} USING vec0"
                         f"({key} INTEGER PRIMARY KEY, embedding FLOAT[{DIMS}])")
            conn.executemany(f"INSERT INTO {table}({key}, embedding) VALUES (?, ?)", rows)
            conn.execute("UPDATE embeddings_meta SET model_id=?, dims=?, created_at=? "
                         "WHERE table_name=?", (model_id, DIMS, now_iso(), table))
