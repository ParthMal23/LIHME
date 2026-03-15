import math
import sqlite3
import struct

from app.core.config import DB_PATH, EMBED_DIM
from app.core.embeddings import normalize_vector
from app.memory.canonical import infer_metadata_from_memory, normalize_label

# H-MEM Layer levels
LAYER_DOMAIN = "domain"
LAYER_CATEGORY = "category"
LAYER_TRACE = "trace"
LAYER_EPISODE = "episode"


def _serialize_vector(vec: list[float]) -> bytes:
    """Normalize to unit length, then serialize to bytes for sqlite-vec."""
    vec = normalize_vector(vec)
    return struct.pack(f"{len(vec)}f", *vec)


def get_connection() -> sqlite3.Connection:
    """Create a new SQLite connection with WAL mode and sqlite-vec loaded."""
    import sqlite_vec

    conn = sqlite3.connect(str(DB_PATH))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the H-MEM hierarchical schema."""
    conn = get_connection()
    conn.executescript(f"""
        CREATE TABLE IF NOT EXISTS nodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            layer TEXT NOT NULL CHECK(layer IN ('domain', 'category', 'trace', 'episode')),
            label TEXT NOT NULL,
            content TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            entity TEXT NOT NULL DEFAULT '',
            attribute TEXT NOT NULL DEFAULT '',
            value_text TEXT NOT NULL DEFAULT '',
            value_type TEXT NOT NULL DEFAULT '',
            single_valued INTEGER NOT NULL DEFAULT 0,
            importance REAL DEFAULT 0.5,
            parent_id INTEGER REFERENCES nodes(id) ON DELETE CASCADE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_nodes_layer ON nodes(layer);
        CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);
        CREATE INDEX IF NOT EXISTS idx_nodes_label ON nodes(label);

        CREATE VIRTUAL TABLE IF NOT EXISTS node_vectors USING vec0(
            id INTEGER PRIMARY KEY,
            embedding FLOAT[{EMBED_DIM}]
        );
    """)
    _ensure_metadata_columns(conn)
    conn.commit()
    conn.close()


def _ensure_metadata_columns(conn: sqlite3.Connection) -> None:
    """Add metadata columns for older DBs that predate canonical memory fields."""
    existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(nodes)").fetchall()}
    column_defs = {
        "entity": "TEXT NOT NULL DEFAULT ''",
        "attribute": "TEXT NOT NULL DEFAULT ''",
        "value_text": "TEXT NOT NULL DEFAULT ''",
        "value_type": "TEXT NOT NULL DEFAULT ''",
        "single_valued": "INTEGER NOT NULL DEFAULT 0",
    }
    for column, ddl in column_defs.items():
        if column not in existing_columns:
            conn.execute(f"ALTER TABLE nodes ADD COLUMN {column} {ddl}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_entity_attr ON nodes(layer, entity, attribute)")


# ---------------------------------------------------------------------------
# Node CRUD
# ---------------------------------------------------------------------------

def find_node(layer: str, label: str, parent_id: int | None = None) -> dict | None:
    """Find a node by layer, label, and optional parent.

    Uses normalized (lowercase, stripped, underscore-delimited) label for lookup
    to prevent duplicate nodes from case/formatting differences.
    """
    normalized = normalize_label(label)
    conn = get_connection()
    if parent_id is not None:
        row = conn.execute(
            "SELECT * FROM nodes WHERE layer = ? AND label = ? AND parent_id = ?",
            (layer, normalized, parent_id),
        ).fetchone()
        # Fallback: case-insensitive match for legacy nodes stored before normalization
        if not row:
            row = conn.execute(
                "SELECT * FROM nodes WHERE layer = ? AND LOWER(label) = LOWER(?) AND parent_id = ?",
                (layer, label, parent_id),
            ).fetchone()
    else:
        row = conn.execute(
            "SELECT * FROM nodes WHERE layer = ? AND label = ? AND parent_id IS NULL",
            (layer, normalized),
        ).fetchone()
        if not row:
            row = conn.execute(
                "SELECT * FROM nodes WHERE layer = ? AND LOWER(label) = LOWER(?) AND parent_id IS NULL",
                (layer, label),
            ).fetchone()
    conn.close()
    return dict(row) if row else None


def create_node(
    layer: str,
    label: str,
    content: str,
    embedding: list[float],
    importance: float = 0.5,
    parent_id: int | None = None,
    summary: str = "",
    entity: str = "",
    attribute: str = "",
    value_text: str = "",
    value_type: str = "",
    single_valued: bool = False,
) -> int:
    """Create a new node in the tree and store its embedding."""
    label = normalize_label(label) if layer != LAYER_EPISODE else label
    conn = get_connection()
    cursor = conn.execute(
        """
        INSERT INTO nodes (
            layer, label, content, summary, entity, attribute, value_text, value_type,
            single_valued, importance, parent_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            layer,
            label,
            content,
            summary,
            entity,
            attribute,
            value_text,
            value_type,
            int(single_valued),
            importance,
            parent_id,
        ),
    )
    node_id = cursor.lastrowid
    conn.execute(
        "INSERT INTO node_vectors (id, embedding) VALUES (?, ?)",
        (node_id, _serialize_vector(embedding)),
    )
    conn.commit()
    conn.close()
    return node_id


def update_node_content(node_id: int, content: str, embedding: list[float], summary: str = "") -> None:
    """Update a node's content, embedding, and summary."""
    conn = get_connection()
    conn.execute(
        "UPDATE nodes SET content = ?, summary = ?, last_accessed = CURRENT_TIMESTAMP WHERE id = ?",
        (content, summary, node_id),
    )
    # sqlite-vec doesn't support UPDATE, so delete and re-insert
    conn.execute("DELETE FROM node_vectors WHERE id = ?", (node_id,))
    conn.execute(
        "INSERT INTO node_vectors (id, embedding) VALUES (?, ?)",
        (node_id, _serialize_vector(embedding)),
    )
    conn.commit()
    conn.close()


def update_node_representation(
    node_id: int,
    content: str,
    embedding: list[float],
    summary: str = "",
    touch_accessed: bool = False,
) -> None:
    """Update a node's text representation and vector embedding."""
    conn = get_connection()
    if touch_accessed:
        conn.execute(
            "UPDATE nodes SET content = ?, summary = ?, last_accessed = CURRENT_TIMESTAMP WHERE id = ?",
            (content, summary, node_id),
        )
    else:
        conn.execute(
            "UPDATE nodes SET content = ?, summary = ? WHERE id = ?",
            (content, summary, node_id),
        )

    conn.execute("DELETE FROM node_vectors WHERE id = ?", (node_id,))
    conn.execute(
        "INSERT INTO node_vectors (id, embedding) VALUES (?, ?)",
        (node_id, _serialize_vector(embedding)),
    )
    conn.commit()
    conn.close()


def update_node_metadata(
    node_id: int,
    entity: str = "",
    attribute: str = "",
    value_text: str = "",
    value_type: str = "",
    single_valued: bool = False,
) -> None:
    """Update canonical metadata fields for a node."""
    conn = get_connection()
    conn.execute(
        """
        UPDATE nodes
        SET entity = ?, attribute = ?, value_text = ?, value_type = ?, single_valued = ?
        WHERE id = ?
        """,
        (entity, attribute, value_text, value_type, int(single_valued), node_id),
    )
    conn.commit()
    conn.close()


def touch_episodes(episode_ids: list[int]) -> None:
    """Update last_accessed timestamp for episodes that were actually used in a response.

    Call this ONLY after the agent has included these memories in its reply,
    not during search. This makes temporal decay meaningful — only memories
    the agent actually used get their timestamps refreshed.
    """
    if not episode_ids:
        return
    conn = get_connection()
    placeholders = ",".join("?" for _ in episode_ids)
    conn.execute(
        f"UPDATE nodes SET last_accessed = CURRENT_TIMESTAMP WHERE id IN ({placeholders})",
        episode_ids,
    )
    conn.commit()
    conn.close()


def backfill_episode_metadata() -> dict:
    """Infer canonical metadata for existing episode memories missing it."""
    conn = get_connection()
    episodes = conn.execute(
        """
        SELECT ep.id, ep.content, ep.entity, ep.attribute, ep.value_text, tr.label AS trace_label,
               cat.label AS category_label, dom.label AS domain_label
        FROM nodes ep
        JOIN nodes tr ON tr.id = ep.parent_id
        JOIN nodes cat ON cat.id = tr.parent_id
        JOIN nodes dom ON dom.id = cat.parent_id
        WHERE ep.layer = 'episode'
        """
    ).fetchall()

    updated = 0
    for row in episodes:
        row = dict(row)
        if row["entity"] and row["attribute"] and row["value_text"]:
            continue
        inferred = infer_metadata_from_memory(
            content=row["content"],
            trace_label=row["trace_label"],
            category_label=row["category_label"],
            domain_label=row["domain_label"],
        )
        conn.execute(
            """
            UPDATE nodes
            SET entity = ?, attribute = ?, value_text = ?, value_type = ?, single_valued = ?
            WHERE id = ?
            """,
            (
                inferred["entity"],
                inferred["attribute"],
                inferred["value_text"],
                inferred["value_type"],
                int(inferred["single_valued"]),
                row["id"],
            ),
        )
        updated += 1

    conn.commit()
    conn.close()
    return {"updated": updated}


def normalize_all_embeddings() -> dict:
    """Re-normalize all stored embeddings to unit length (one-time migration).

    Reads all vectors, identifies non-normalized ones, then applies updates
    in a single batch. Verifies no vectors are lost during the process.
    """
    conn = get_connection()
    rows = conn.execute("SELECT id, embedding FROM node_vectors").fetchall()
    total = len(rows)

    # Collect all updates needed (don't modify while iterating)
    updates: list[tuple[int, bytes]] = []
    for row in rows:
        node_id = row["id"]
        blob = row["embedding"]
        dim = len(blob) // 4
        vec = list(struct.unpack(f"{dim}f", blob))
        norm = math.sqrt(sum(x * x for x in vec))
        if abs(norm - 1.0) < 1e-5:
            continue  # Already normalized
        normalized = normalize_vector(vec)
        updates.append((node_id, struct.pack(f"{dim}f", *normalized)))

    if not updates:
        conn.close()
        return {"total": total, "updated": 0}

    # Apply updates one at a time with delete+insert per row
    for node_id, blob in updates:
        conn.execute("DELETE FROM node_vectors WHERE id = ?", (node_id,))
        conn.execute(
            "INSERT INTO node_vectors (id, embedding) VALUES (?, ?)",
            (node_id, blob),
        )

    # Verify no vectors were lost
    after_count = conn.execute("SELECT COUNT(*) FROM node_vectors").fetchone()[0]
    if after_count != total:
        conn.rollback()
        conn.close()
        raise RuntimeError(
            f"Embedding normalization lost vectors: {total} before, {after_count} after. Rolled back."
        )

    conn.commit()
    conn.close()
    return {"total": total, "updated": len(updates)}


def recanonicalize_episode_metadata(force: bool = False) -> dict:
    """Recompute canonical metadata for episode memories and collapse stale single-valued duplicates."""
    conn = get_connection()
    episodes = conn.execute(
        """
        SELECT ep.id, ep.content, ep.entity, ep.attribute, ep.value_text, ep.value_type, ep.single_valued,
               tr.label AS trace_label, cat.label AS category_label, dom.label AS domain_label
        FROM nodes ep
        JOIN nodes tr ON tr.id = ep.parent_id
        JOIN nodes cat ON cat.id = tr.parent_id
        JOIN nodes dom ON dom.id = cat.parent_id
        WHERE ep.layer = 'episode'
        """
    ).fetchall()

    updated = 0
    for row in episodes:
        row = dict(row)
        inferred = infer_metadata_from_memory(
            content=row["content"],
            trace_label=row["trace_label"],
            category_label=row["category_label"],
            domain_label=row["domain_label"],
        )
        changed = (
            row["entity"] != inferred["entity"]
            or row["attribute"] != inferred["attribute"]
            or row["value_text"] != inferred["value_text"]
            or row["value_type"] != inferred["value_type"]
            or int(row["single_valued"]) != int(inferred["single_valued"])
        )
        if force or changed:
            conn.execute(
                """
                UPDATE nodes
                SET entity = ?, attribute = ?, value_text = ?, value_type = ?, single_valued = ?
                WHERE id = ?
                """,
                (
                    inferred["entity"],
                    inferred["attribute"],
                    inferred["value_text"],
                    inferred["value_type"],
                    int(inferred["single_valued"]),
                    row["id"],
                ),
            )
            updated += 1

    duplicates_removed = 0
    duplicate_groups = conn.execute(
        """
        SELECT ep.entity, ep.attribute
        FROM nodes ep
        WHERE ep.layer = 'episode'
          AND ep.single_valued = 1
          AND ep.entity != ''
          AND ep.attribute != ''
        GROUP BY ep.entity, ep.attribute
        HAVING COUNT(*) > 1
        """
    ).fetchall()

    for group in duplicate_groups:
        rows = conn.execute(
            """
            SELECT ep.id
            FROM nodes ep
            WHERE ep.layer = 'episode'
              AND ep.entity = ?
              AND ep.attribute = ?
            ORDER BY ep.id DESC
            """,
            (group["entity"], group["attribute"]),
        ).fetchall()
        keep_id = rows[0]["id"]
        drop_ids = [row["id"] for row in rows[1:]]
        if drop_ids:
            placeholders = ",".join("?" for _ in drop_ids)
            conn.execute(f"DELETE FROM node_vectors WHERE id IN ({placeholders})", drop_ids)
            conn.execute(f"DELETE FROM nodes WHERE id IN ({placeholders})", drop_ids)
            duplicates_removed += len(drop_ids)

    conn.commit()
    conn.close()
    return {"updated": updated, "duplicates_removed": duplicates_removed}


def get_children(parent_id: int, layer: str | None = None) -> list[dict]:
    """Get all child nodes of a parent, optionally filtered by layer."""
    conn = get_connection()
    if layer:
        rows = conn.execute(
            "SELECT * FROM nodes WHERE parent_id = ? AND layer = ? ORDER BY label",
            (parent_id, layer),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM nodes WHERE parent_id = ? ORDER BY label",
            (parent_id,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_node(node_id: int) -> dict | None:
    """Fetch a node by ID."""
    conn = get_connection()
    row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_ancestor_ids(node_id: int) -> list[int]:
    """Return ancestor IDs from parent upwards."""
    conn = get_connection()
    ancestors = []
    current = node_id
    while True:
        row = conn.execute("SELECT parent_id FROM nodes WHERE id = ?", (current,)).fetchone()
        if not row or row["parent_id"] is None:
            break
        parent_id = row["parent_id"]
        ancestors.append(parent_id)
        current = parent_id
    conn.close()
    return ancestors


def get_domains() -> list[dict]:
    """Get all domain-level nodes."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM nodes WHERE layer = 'domain' ORDER BY label"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_node_embedding(node_id: int) -> list[float] | None:
    """Read back a stored embedding vector for a node."""
    conn = get_connection()
    row = conn.execute("SELECT embedding FROM node_vectors WHERE id = ?", (node_id,)).fetchone()
    conn.close()
    if not row:
        return None
    blob = row[0]
    dim = len(blob) // 4  # float32 = 4 bytes
    return list(struct.unpack(f"{dim}f", blob))


def _l2_distance(a: list[float], b: list[float]) -> float:
    """Compute L2 (Euclidean) distance between two vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def rank_nodes_by_distance(
    nodes: list[dict], query_embedding: list[float]
) -> list[dict]:
    """Compute exact L2 distances from query to a set of nodes.

    Unlike sqlite-vec k-nearest search, this guarantees all nodes are ranked.
    Use for small node sets (domains, children of a parent) where exhaustive
    comparison is fast and avoids the k-filter problem.
    """
    conn = get_connection()
    results = []
    for node in nodes:
        row = conn.execute(
            "SELECT embedding FROM node_vectors WHERE id = ?", (node["id"],)
        ).fetchone()
        if not row:
            continue
        blob = row[0]
        dim = len(blob) // 4
        stored = struct.unpack(f"{dim}f", blob)
        dist = _l2_distance(query_embedding, list(stored))
        results.append({"id": node["id"], "label": node["label"], "distance": dist})
    conn.close()
    return sorted(results, key=lambda x: x["distance"])


# ---------------------------------------------------------------------------
# Hierarchical insertion: Domain → Category → Trace → Episode
# ---------------------------------------------------------------------------

def insert_episode(
    domain_label: str,
    category_label: str,
    trace_label: str,
    content: str,
    embedding: list[float],
    importance: float = 0.5,
    domain_embedding: list[float] | None = None,
    category_embedding: list[float] | None = None,
    trace_embedding: list[float] | None = None,
    entity: str = "",
    attribute: str = "",
    value_text: str = "",
    value_type: str = "",
    single_valued: bool = False,
) -> int:
    """Insert a fact into the tree, creating domain/category/trace nodes as needed.

    Returns the episode node ID.
    """
    # Normalize labels to prevent duplicates from case/formatting differences
    domain_label = normalize_label(domain_label)
    category_label = normalize_label(category_label)
    trace_label = normalize_label(trace_label)

    # Domain
    domain = find_node(LAYER_DOMAIN, domain_label)
    if not domain:
        d_emb = domain_embedding or embedding
        domain_id = create_node(LAYER_DOMAIN, domain_label, domain_label, d_emb, importance=0.5)
    else:
        domain_id = domain["id"]

    # Category
    category = find_node(LAYER_CATEGORY, category_label, parent_id=domain_id)
    if not category:
        c_emb = category_embedding or embedding
        category_id = create_node(LAYER_CATEGORY, category_label, category_label, c_emb, importance=0.5, parent_id=domain_id)
    else:
        category_id = category["id"]

    # Trace
    trace = find_node(LAYER_TRACE, trace_label, parent_id=category_id)
    if not trace:
        t_emb = trace_embedding or embedding
        trace_id = create_node(LAYER_TRACE, trace_label, trace_label, t_emb, importance=0.5, parent_id=category_id)
    else:
        trace_id = trace["id"]

    # Episode (leaf)
    episode_id = create_node(
        LAYER_EPISODE,
        trace_label,
        content,
        embedding,
        importance=importance,
        parent_id=trace_id,
        entity=entity,
        attribute=attribute,
        value_text=value_text,
        value_type=value_type,
        single_valued=single_valued,
    )
    return episode_id


def find_episode_by_metadata(domain: str, entity: str, attribute: str) -> list[dict]:
    """Find episode memories matching canonical domain/entity/attribute identity."""
    domain = normalize_label(domain)
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT ep.*
        FROM nodes ep
        JOIN nodes tr ON tr.id = ep.parent_id
        JOIN nodes cat ON cat.id = tr.parent_id
        JOIN nodes dom ON dom.id = cat.parent_id
        WHERE ep.layer = 'episode'
          AND dom.label = ?
          AND ep.entity = ?
          AND ep.attribute = ?
        ORDER BY ep.id DESC
        """,
        (domain, entity, attribute),
    ).fetchall()
    if not rows:
        rows = conn.execute(
            """
            SELECT ep.*
            FROM nodes ep
            WHERE ep.layer = 'episode'
              AND ep.entity = ?
              AND ep.attribute = ?
            ORDER BY ep.id DESC
            """,
            (entity, attribute),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def find_trace_by_episode_metadata(domain: str, entity: str, attribute: str) -> dict | None:
    """Find the trace node that currently stores a canonical fact identity."""
    domain = normalize_label(domain)
    conn = get_connection()
    row = conn.execute(
        """
        SELECT tr.*
        FROM nodes ep
        JOIN nodes tr ON tr.id = ep.parent_id
        JOIN nodes cat ON cat.id = tr.parent_id
        JOIN nodes dom ON dom.id = cat.parent_id
        WHERE ep.layer = 'episode'
          AND dom.label = ?
          AND ep.entity = ?
          AND ep.attribute = ?
        ORDER BY ep.id DESC
        LIMIT 1
        """,
        (domain, entity, attribute),
    ).fetchone()
    if not row:
        row = conn.execute(
            """
            SELECT tr.*
            FROM nodes ep
            JOIN nodes tr ON tr.id = ep.parent_id
            WHERE ep.layer = 'episode'
              AND ep.entity = ?
              AND ep.attribute = ?
            ORDER BY ep.id DESC
            LIMIT 1
            """,
            (entity, attribute),
        ).fetchone()
    conn.close()
    return dict(row) if row else None


def _summarize_node_from_children(node: dict, children: list[dict]) -> str:
    """Build a rich deterministic summary from child nodes for semantic routing.

    When rebuilt bottom-up (trace -> category -> domain), each level's summary
    incorporates the summaries below it, producing embeddings that capture
    the full semantic range of the subtree.
    """
    snippets = []
    for child in children[:15]:
        if child["layer"] == LAYER_EPISODE:
            text = child["content"].strip()
        else:
            # For internal nodes, prefer their summary (which is already rich
            # if rebuilt bottom-up) over bare labels
            text = (child.get("summary") or child["label"]).strip()
        if text and text not in snippets:
            snippets.append(text[:250])

    if not snippets:
        return node["label"]

    label = node["label"].replace("_", " ")
    summary = f"{label} — {' | '.join(snippets)}"
    return summary[:2000]


async def refresh_internal_node(node_id: int) -> None:
    """Rebuild an internal node's summary and embedding from its children."""
    from app.core.embeddings import get_embedding

    node = get_node(node_id)
    if not node or node["layer"] == LAYER_EPISODE:
        return

    children = get_children(node_id)
    summary = _summarize_node_from_children(node, children)
    # The summary already starts with the label, so use it directly as routing text
    embedding = await get_embedding(summary)
    update_node_representation(
        node_id=node_id,
        content=node["label"],
        embedding=embedding,
        summary=summary,
        touch_accessed=False,
    )


async def refresh_ancestor_chain(node_id: int) -> None:
    """Refresh internal ancestor nodes bottom-up after an insertion."""
    ancestors = get_ancestor_ids(node_id)
    for ancestor_id in ancestors:
        await refresh_internal_node(ancestor_id)


async def rebuild_internal_nodes() -> None:
    """Recompute summaries and embeddings for all internal nodes."""
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT id
        FROM nodes
        WHERE layer IN ('trace', 'category', 'domain')
        ORDER BY CASE layer
            WHEN 'trace' THEN 1
            WHEN 'category' THEN 2
            WHEN 'domain' THEN 3
        END, id
        """
    ).fetchall()
    conn.close()

    for row in rows:
        await refresh_internal_node(row["id"])


# ---------------------------------------------------------------------------
# Hierarchical search: deterministic routing + vector search within subtree
# ---------------------------------------------------------------------------

def search_within_subtree(parent_id: int, query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """Vector search only among episodes that are descendants of parent_id."""
    conn = get_connection()
    # Get all episode IDs under this subtree (could be category or trace)
    episode_ids = _get_descendant_episodes(conn, parent_id)

    if not episode_ids:
        conn.close()
        return []

    # Do vector search across all episodes, then filter to our subtree
    rows = conn.execute(
        f"""
        SELECT n.id, n.content, n.importance, n.created_at, n.parent_id, v.distance
        FROM node_vectors v
        JOIN nodes n ON n.id = v.id
        WHERE v.embedding MATCH ?
            AND k = ?
            AND n.layer = 'episode'
        ORDER BY v.distance
        """,
        (_serialize_vector(query_embedding), min(top_k * 5, 50)),
    ).fetchall()

    results = []
    for row in rows:
        if row["id"] in episode_ids:
            results = [*results, {
                "id": row["id"],
                "content": row["content"],
                "importance": row["importance"],
                "created_at": row["created_at"],
                "distance": row["distance"],
            }]
            if len(results) >= top_k:
                break

    conn.close()
    return results


def search_all_episodes(query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """Flat vector search across all episode nodes (fallback)."""
    conn = get_connection()
    rows = conn.execute(
        """
        SELECT n.id, n.content, n.importance, n.created_at, v.distance
        FROM node_vectors v
        JOIN nodes n ON n.id = v.id
        WHERE v.embedding MATCH ?
            AND k = ?
            AND n.layer = 'episode'
        ORDER BY v.distance
        """,
        (_serialize_vector(query_embedding), top_k),
    ).fetchall()

    results = []
    for row in rows:
        results = [*results, {
            "id": row["id"],
            "content": row["content"],
            "importance": row["importance"],
            "created_at": row["created_at"],
            "distance": row["distance"],
        }]

    conn.close()
    return results


def _get_descendant_episodes(conn: sqlite3.Connection, parent_id: int) -> set[int]:
    """Recursively collect all episode node IDs under a parent."""
    episode_ids = set()
    children = conn.execute(
        "SELECT id, layer FROM nodes WHERE parent_id = ?", (parent_id,)
    ).fetchall()
    for child in children:
        if child["layer"] == LAYER_EPISODE:
            episode_ids.add(child["id"])
        else:
            episode_ids |= _get_descendant_episodes(conn, child["id"])
    return episode_ids


# ---------------------------------------------------------------------------
# Deletion and search (backwards-compatible wrappers for extractor)
# ---------------------------------------------------------------------------

def save_memory(content: str, embedding: list[float], importance: float = 0.5) -> int:
    """Legacy wrapper — saves as a flat episode under Uncategorized."""
    return insert_episode(
        domain_label="General",
        category_label="Uncategorized",
        trace_label="misc",
        content=content,
        embedding=embedding,
        importance=importance,
    )


def search_memories(query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """Legacy wrapper — flat search across all episodes."""
    return search_all_episodes(query_embedding, top_k)


def remove_memory(memory_id: int) -> None:
    """Delete a node and its vector."""
    conn = get_connection()
    conn.execute("DELETE FROM node_vectors WHERE id = ?", (memory_id,))
    conn.execute("DELETE FROM nodes WHERE id = ?", (memory_id,))
    conn.commit()
    conn.close()


def get_memory_count() -> int:
    """Count episode (leaf) nodes."""
    conn = get_connection()
    count = conn.execute("SELECT COUNT(*) FROM nodes WHERE layer = 'episode'").fetchone()[0]
    conn.close()
    return count


def get_tree_stats() -> dict:
    """Get node counts per layer."""
    conn = get_connection()
    rows = conn.execute("SELECT layer, COUNT(*) as cnt FROM nodes GROUP BY layer").fetchall()
    conn.close()
    return {row["layer"]: row["cnt"] for row in rows}
