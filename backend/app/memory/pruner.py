"""Iteration 4: Pruning & Forgetting

Multi-signal scoring, SSDP branch merging, and label normalization
for the H-MEM hierarchical memory tree.
"""

import logging
import math
from datetime import datetime, timezone

from app.core.embeddings import get_embedding
from app.memory.database import (
    get_connection,
    _serialize_vector,
    LAYER_DOMAIN,
    LAYER_CATEGORY,
    LAYER_TRACE,
    LAYER_EPISODE,
    get_children,
    remove_memory,
    update_node_content,
)

logger = logging.getLogger(__name__)

# Scoring constants
DECAY_HALF_LIFE_DAYS = 30  # Memory strength halves every 30 days
MIN_SCORE_THRESHOLD = 0.05  # Episodes below this composite score get pruned
MERGE_SIMILARITY_THRESHOLD = 0.95  # Cosine similarity above this triggers SSDP merge


# ---------------------------------------------------------------------------
# Multi-signal scoring
# ---------------------------------------------------------------------------

def temporal_decay(last_accessed: str, half_life_days: float = DECAY_HALF_LIFE_DAYS) -> float:
    """Exponential decay based on time since last access.

    Returns a value in (0, 1] where 1.0 means just accessed,
    0.5 means accessed half_life_days ago, etc.
    """
    if not last_accessed:
        return 0.1
    try:
        accessed_dt = datetime.fromisoformat(last_accessed)
    except (ValueError, TypeError):
        return 0.1

    now = datetime.now()
    age_days = max((now - accessed_dt).total_seconds() / 86400, 0)
    return math.pow(0.5, age_days / half_life_days)


def composite_score(
    cosine_distance: float,
    importance: float,
    last_accessed: str,
) -> float:
    """Combine relevance, importance, and recency into a single score.

    score = relevance * importance * decay
    where relevance = 1 - cosine_distance (clamped to [0, 1])
    """
    relevance = max(0.0, min(1.0, 1.0 - cosine_distance))
    decay = temporal_decay(last_accessed)
    return relevance * importance * decay


# ---------------------------------------------------------------------------
# Scored search (replaces pure-distance ranking)
# ---------------------------------------------------------------------------

def scored_search_all_episodes(query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """Vector search across all episodes, re-ranked by composite score."""
    conn = get_connection()
    # Fetch more candidates than needed so re-ranking has room
    fetch_k = min(max(top_k * 10, 50), 200)
    rows = conn.execute(
        """
        SELECT n.id, n.content, n.importance, n.created_at, n.last_accessed, v.distance
        FROM node_vectors v
        JOIN nodes n ON n.id = v.id
        WHERE v.embedding MATCH ?
            AND k = ?
            AND n.layer = 'episode'
        ORDER BY v.distance
        """,
        (_serialize_vector(query_embedding), fetch_k),
    ).fetchall()

    results = []
    for row in rows:
        score = composite_score(row["distance"], row["importance"], row["last_accessed"])
        results = [*results, {
            "id": row["id"],
            "content": row["content"],
            "importance": row["importance"],
            "created_at": row["created_at"],
            "last_accessed": row["last_accessed"],
            "distance": row["distance"],
            "score": score,
        }]

    # Sort by composite score descending (higher = better)
    results = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

    # Update last_accessed for returned results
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


def scored_search_within_subtree(
    parent_id: int,
    query_embedding: list[float],
    top_k: int = 5,
) -> list[dict]:
    """Vector search within a subtree, re-ranked by composite score."""
    from app.memory.database import _get_descendant_episodes

    conn = get_connection()
    episode_ids = _get_descendant_episodes(conn, parent_id)

    if not episode_ids:
        conn.close()
        return []

    fetch_k = min(max(top_k * 20, 100), 250)
    rows = conn.execute(
        """
        SELECT n.id, n.content, n.importance, n.created_at, n.last_accessed, v.distance
        FROM node_vectors v
        JOIN nodes n ON n.id = v.id
        WHERE v.embedding MATCH ?
            AND k = ?
            AND n.layer = 'episode'
        ORDER BY v.distance
        """,
        (_serialize_vector(query_embedding), fetch_k),
    ).fetchall()

    results = []
    for row in rows:
        if row["id"] in episode_ids:
            score = composite_score(row["distance"], row["importance"], row["last_accessed"])
            results = [*results, {
                "id": row["id"],
                "content": row["content"],
                "importance": row["importance"],
                "created_at": row["created_at"],
                "last_accessed": row["last_accessed"],
                "distance": row["distance"],
                "score": score,
            }]

    results = sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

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


# ---------------------------------------------------------------------------
# SSDP: Semantic Similarity-Based Dynamic Pruning
# ---------------------------------------------------------------------------

def _cosine_similarity_from_db(conn, id_a: int, id_b: int) -> float:
    """Compute cosine similarity between two node vectors via the DB.

    sqlite-vec stores vectors, so we retrieve them and compute manually.
    Returns similarity in [-1, 1] where 1.0 = identical.
    """
    import struct
    from app.core.config import EMBED_DIM

    row_a = conn.execute(
        "SELECT embedding FROM node_vectors WHERE id = ?", (id_a,)
    ).fetchone()
    row_b = conn.execute(
        "SELECT embedding FROM node_vectors WHERE id = ?", (id_b,)
    ).fetchone()

    if not row_a or not row_b:
        return 0.0

    vec_a = list(struct.unpack(f"{EMBED_DIM}f", row_a[0]))
    vec_b = list(struct.unpack(f"{EMBED_DIM}f", row_b[0]))

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


async def merge_similar_siblings(layer: str = LAYER_TRACE) -> dict:
    """SSDP: Find sibling nodes at the given layer with high similarity and merge them.

    When two siblings have cosine similarity > threshold:
    - Keep the one with more children (or the older one)
    - Re-parent children of the merged node to the survivor
    - Remove the empty merged node

    Returns stats about merges performed.
    """
    conn = get_connection()
    merges = 0

    # Get all parent nodes that have children at the target layer
    if layer == LAYER_TRACE:
        parent_layer = LAYER_CATEGORY
    elif layer == LAYER_CATEGORY:
        parent_layer = LAYER_DOMAIN
    elif layer == LAYER_DOMAIN:
        # Domains have no parent — compare all domains to each other
        parent_layer = None
    else:
        conn.close()
        return {"merges": 0, "layer": layer}

    if parent_layer:
        parents = conn.execute(
            "SELECT DISTINCT id FROM nodes WHERE layer = ?", (parent_layer,)
        ).fetchall()
    else:
        parents = [{"id": None}]  # Sentinel for domain-level merge

    for parent in parents:
        parent_id = parent["id"] if parent_layer else None

        if parent_id is not None:
            siblings = conn.execute(
                "SELECT id, label FROM nodes WHERE parent_id = ? AND layer = ? ORDER BY id",
                (parent_id, layer),
            ).fetchall()
        else:
            siblings = conn.execute(
                "SELECT id, label FROM nodes WHERE layer = ? AND parent_id IS NULL ORDER BY id",
                (layer,),
            ).fetchall()

        siblings = [dict(s) for s in siblings]
        if len(siblings) < 2:
            continue

        merged_ids = set()
        for i in range(len(siblings)):
            if siblings[i]["id"] in merged_ids:
                continue
            for j in range(i + 1, len(siblings)):
                if siblings[j]["id"] in merged_ids:
                    continue

                sim = _cosine_similarity_from_db(conn, siblings[i]["id"], siblings[j]["id"])
                if sim >= MERGE_SIMILARITY_THRESHOLD:
                    # Count children to decide survivor
                    count_i = conn.execute(
                        "SELECT COUNT(*) FROM nodes WHERE parent_id = ?",
                        (siblings[i]["id"],),
                    ).fetchone()[0]
                    count_j = conn.execute(
                        "SELECT COUNT(*) FROM nodes WHERE parent_id = ?",
                        (siblings[j]["id"],),
                    ).fetchone()[0]

                    if count_i >= count_j:
                        survivor_id, merged_id = siblings[i]["id"], siblings[j]["id"]
                    else:
                        survivor_id, merged_id = siblings[j]["id"], siblings[i]["id"]

                    # Re-parent children
                    conn.execute(
                        "UPDATE nodes SET parent_id = ? WHERE parent_id = ?",
                        (survivor_id, merged_id),
                    )
                    # Remove merged node and its vector
                    conn.execute("DELETE FROM node_vectors WHERE id = ?", (merged_id,))
                    conn.execute("DELETE FROM nodes WHERE id = ?", (merged_id,))
                    merged_ids.add(merged_id)
                    merges += 1
                    logger.info(
                        "SSDP merged: %s (id=%d) into %s (id=%d), similarity=%.3f",
                        siblings[j]["label"] if merged_id == siblings[j]["id"] else siblings[i]["label"],
                        merged_id,
                        siblings[i]["label"] if survivor_id == siblings[i]["id"] else siblings[j]["label"],
                        survivor_id,
                        sim,
                    )

    conn.commit()
    conn.close()
    return {"merges": merges, "layer": layer}


# ---------------------------------------------------------------------------
# Label normalization (singularize + merge duplicates)
# ---------------------------------------------------------------------------

def _simple_singularize(label: str) -> str:
    """Naive singularization for common suffixes."""
    if label.endswith("ies") and len(label) > 4:
        return label[:-3] + "y"  # hobbies -> hobby
    if label.endswith("ses") and len(label) > 4:
        return label[:-2]  # buses -> bus
    if label.endswith("s") and not label.endswith("ss") and len(label) > 3:
        return label[:-1]  # sports -> sport
    return label


async def normalize_labels() -> dict:
    """Find and merge nodes with labels that are singular/plural variants.

    E.g., "sports" and "sport" at the same layer+parent get merged.
    """
    conn = get_connection()
    merges = 0

    for layer in [LAYER_DOMAIN, LAYER_CATEGORY, LAYER_TRACE]:
        if layer == LAYER_DOMAIN:
            groups = conn.execute(
                "SELECT id, label FROM nodes WHERE layer = ? AND parent_id IS NULL ORDER BY id",
                (layer,),
            ).fetchall()
            parent_ids = [None]
        else:
            parent_ids_rows = conn.execute(
                "SELECT DISTINCT parent_id FROM nodes WHERE layer = ?", (layer,)
            ).fetchall()
            parent_ids = [r[0] for r in parent_ids_rows]

        for pid in parent_ids:
            if pid is not None:
                nodes = conn.execute(
                    "SELECT id, label FROM nodes WHERE layer = ? AND parent_id = ? ORDER BY id",
                    (layer, pid),
                ).fetchall()
            else:
                nodes = conn.execute(
                    "SELECT id, label FROM nodes WHERE layer = ? AND parent_id IS NULL ORDER BY id",
                    (layer,),
                ).fetchall()

            nodes = [dict(n) for n in nodes]

            # Group by singularized label
            label_groups: dict[str, list[dict]] = {}
            for node in nodes:
                singular = _simple_singularize(node["label"])
                if singular not in label_groups:
                    label_groups[singular] = []
                label_groups[singular] = [*label_groups[singular], node]

            # Merge groups with more than one node
            for singular, group in label_groups.items():
                if len(group) < 2:
                    continue

                # Keep the first (oldest) node, merge others into it
                survivor = group[0]
                for duplicate in group[1:]:
                    # Re-parent children
                    conn.execute(
                        "UPDATE nodes SET parent_id = ? WHERE parent_id = ?",
                        (survivor["id"], duplicate["id"]),
                    )
                    conn.execute("DELETE FROM node_vectors WHERE id = ?", (duplicate["id"],))
                    conn.execute("DELETE FROM nodes WHERE id = ?", (duplicate["id"],))
                    merges += 1
                    logger.info(
                        "Label merge: '%s' (id=%d) into '%s' (id=%d)",
                        duplicate["label"], duplicate["id"],
                        survivor["label"], survivor["id"],
                    )

                # Update survivor label to singular form if different
                if survivor["label"] != singular:
                    conn.execute(
                        "UPDATE nodes SET label = ? WHERE id = ?",
                        (singular, survivor["id"]),
                    )

    conn.commit()
    conn.close()
    return {"label_merges": merges}


# ---------------------------------------------------------------------------
# Prune low-score episodes
# ---------------------------------------------------------------------------

async def prune_low_score_episodes(threshold: float = MIN_SCORE_THRESHOLD) -> dict:
    """Remove episodes whose composite score (without query relevance) is below threshold.

    For pruning without a query, we use importance * decay as the score
    (relevance component is omitted since there's no query).
    """
    conn = get_connection()
    episodes = conn.execute(
        "SELECT id, content, importance, last_accessed FROM nodes WHERE layer = 'episode'"
    ).fetchall()

    pruned = 0
    for ep in episodes:
        decay = temporal_decay(ep["last_accessed"])
        score = ep["importance"] * decay
        if score < threshold:
            logger.info(
                "Pruning episode id=%d (score=%.4f, importance=%.2f, decay=%.4f): %s",
                ep["id"], score, ep["importance"], decay, ep["content"][:80],
            )
            conn.execute("DELETE FROM node_vectors WHERE id = ?", (ep["id"],))
            conn.execute("DELETE FROM nodes WHERE id = ?", (ep["id"],))
            pruned += 1

    conn.commit()

    # Clean up empty branch nodes (traces/categories/domains with no children)
    orphans = _cleanup_empty_branches(conn)

    conn.close()
    return {"pruned_episodes": pruned, "removed_empty_branches": orphans}


def _cleanup_empty_branches(conn) -> int:
    """Remove non-episode nodes that have no children (bottom-up)."""
    removed = 0
    for layer in [LAYER_TRACE, LAYER_CATEGORY, LAYER_DOMAIN]:
        while True:
            empties = conn.execute(
                """
                SELECT n.id FROM nodes n
                WHERE n.layer = ?
                  AND NOT EXISTS (SELECT 1 FROM nodes c WHERE c.parent_id = n.id)
                """,
                (layer,),
            ).fetchall()

            if not empties:
                break

            for e in empties:
                conn.execute("DELETE FROM node_vectors WHERE id = ?", (e["id"],))
                conn.execute("DELETE FROM nodes WHERE id = ?", (e["id"],))
                removed += 1

        conn.commit()
    return removed


# ---------------------------------------------------------------------------
# Full maintenance pass
# ---------------------------------------------------------------------------

async def run_maintenance() -> dict:
    """Run all maintenance operations in sequence.

    1. Normalize labels (fix singular/plural duplicates)
    2. SSDP merge at trace level, then category, then domain
    3. Prune low-score episodes
    """
    logger.info("Starting maintenance pass...")

    label_result = await normalize_labels()
    logger.info("Label normalization: %s", label_result)

    ssdp_results = []
    for layer in [LAYER_TRACE, LAYER_CATEGORY, LAYER_DOMAIN]:
        result = await merge_similar_siblings(layer)
        ssdp_results = [*ssdp_results, result]
        logger.info("SSDP %s: %s", layer, result)

    prune_result = await prune_low_score_episodes()
    logger.info("Pruning: %s", prune_result)

    total = {
        "label_merges": label_result["label_merges"],
        "ssdp_merges": sum(r["merges"] for r in ssdp_results),
        "pruned_episodes": prune_result["pruned_episodes"],
        "removed_empty_branches": prune_result["removed_empty_branches"],
    }
    logger.info("Maintenance complete: %s", total)
    return total
