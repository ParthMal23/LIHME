import sqlite3
import struct
from app.core.config import DB_PATH, EMBED_DIM

# H-MEM Layer levels
LAYER_DOMAIN = "domain"
LAYER_CATEGORY = "category"
LAYER_TRACE = "trace"
LAYER_EPISODE = "episode"


def _serialize_vector(vec: list[float]) -> bytes:
    """Serialize a float list to bytes for sqlite-vec."""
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
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Node CRUD
# ---------------------------------------------------------------------------

def find_node(layer: str, label: str, parent_id: int | None = None) -> dict | None:
    """Find a node by layer, label, and optional parent."""
    conn = get_connection()
    if parent_id is not None:
        row = conn.execute(
            "SELECT * FROM nodes WHERE layer = ? AND label = ? AND parent_id = ?",
            (layer, label, parent_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT * FROM nodes WHERE layer = ? AND label = ? AND parent_id IS NULL",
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
) -> int:
    """Create a new node in the tree and store its embedding."""
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO nodes (layer, label, content, summary, importance, parent_id) VALUES (?, ?, ?, ?, ?, ?)",
        (layer, label, content, summary, importance, parent_id),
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
) -> int:
    """Insert a fact into the tree, creating domain/category/trace nodes as needed.

    Returns the episode node ID.
    """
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
    episode_id = create_node(LAYER_EPISODE, trace_label, content, embedding, importance=importance, parent_id=trace_id)
    return episode_id


def _summarize_node_from_children(node: dict, children: list[dict]) -> str:
    """Build a deterministic summary from child nodes for routing."""
    snippets = []
    for child in children[:8]:
        if child["layer"] == LAYER_EPISODE:
            text = child["content"].strip()
        else:
            text = (child.get("summary") or child["label"]).strip()
        if text and text not in snippets:
            snippets.append(text[:160])

    if not snippets:
        return node["label"]

    prefix = f"{node['label']}: "
    summary = prefix + " | ".join(snippets)
    return summary[:1200]


async def refresh_internal_node(node_id: int) -> None:
    """Rebuild an internal node's summary and embedding from its children."""
    from app.core.embeddings import get_embedding

    node = get_node(node_id)
    if not node or node["layer"] == LAYER_EPISODE:
        return

    children = get_children(node_id)
    summary = _summarize_node_from_children(node, children)
    routing_text = f"{node['label']}. {summary}" if summary != node["label"] else node["label"]
    embedding = await get_embedding(routing_text)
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

    # Update last_accessed
    if results:
        ids = [r["id"] for r in results]
        placeholders = ",".join("?" for _ in ids)
        conn.execute(
            f"UPDATE nodes SET last_accessed = CURRENT_TIMESTAMP WHERE id IN ({placeholders})",
            ids,
        )
        conn.commit()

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

    if results:
        ids = [r["id"] for r in results]
        placeholders = ",".join("?" for _ in ids)
        conn.execute(
            f"UPDATE nodes SET last_accessed = CURRENT_TIMESTAMP WHERE id IN ({placeholders})",
            ids,
        )
        conn.commit()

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
