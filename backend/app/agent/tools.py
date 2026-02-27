import logging
from langchain_core.tools import tool
from app.core.embeddings import get_embedding
from app.memory.database import (
    get_memory_count,
    get_domains,
    get_children,
    _serialize_vector,
    LAYER_CATEGORY,
    LAYER_TRACE,
    LAYER_EPISODE,
)
from app.memory.pruner import (
    scored_search_all_episodes,
    composite_score,
)

logger = logging.getLogger(__name__)

# If the best node at any level is farther than this, fall back to flat
MAX_DOMAIN_DISTANCE = 1.15

# Include a runner-up only if within this margin of the best
RUNNER_UP_MARGIN = 0.1


def _select_best_nodes(rows: list, max_distance: float = MAX_DOMAIN_DISTANCE) -> list:
    """Pick the best node, plus a runner-up if very close to the best."""
    if not rows:
        return []

    best = rows[0]
    if best["distance"] > max_distance:
        return []

    selected = [best]
    if len(rows) > 1 and rows[1]["distance"] - best["distance"] < RUNNER_UP_MARGIN:
        selected = [*selected, rows[1]]

    return selected


def _vector_match_children(conn, parent_id: int, layer: str, query_embedding: list[float]) -> list:
    """Vector-match children of a parent at a given layer. Returns sorted by distance."""
    children = get_children(parent_id, layer)
    if not children:
        return []

    # Over-fetch from vector index, then filter to our children
    child_ids = {c["id"] for c in children}
    rows = conn.execute(
        """
        SELECT n.id, n.label, v.distance
        FROM node_vectors v
        JOIN nodes n ON n.id = v.id
        WHERE v.embedding MATCH ?
            AND k = ?
        ORDER BY v.distance
        """,
        (_serialize_vector(query_embedding), min(len(child_ids) * 5, 50)),
    ).fetchall()

    return [dict(r) for r in rows if r["id"] in child_ids]


@tool
async def search_memory(query: str) -> str:
    """Search long-term memory for facts about the user relevant to the current query.

    Use this when the user asks something that might relate to previously shared
    information, or when you need context about the user to give a personalized answer.

    Args:
        query: The search query describing what information you are looking for.
    """
    count = get_memory_count()
    if count == 0:
        return "No memories stored yet."

    embedding = await get_embedding(query)

    # Step 1: Route to best domain
    domains = get_domains()
    if domains:
        from app.memory.database import get_connection
        conn = get_connection()

        domain_rows = conn.execute(
            """
            SELECT n.id, n.label, v.distance
            FROM node_vectors v
            JOIN nodes n ON n.id = v.id
            WHERE v.embedding MATCH ?
                AND k = ?
                AND n.layer = 'domain'
            ORDER BY v.distance
            """,
            (_serialize_vector(embedding), min(len(domains) * 5, 50)),
        ).fetchall()

        selected_domains = _select_best_nodes(domain_rows)

        if selected_domains:
            all_episodes = []

            for domain in selected_domains:
                # Step 2: Route to best category within this domain
                cat_rows = _vector_match_children(conn, domain["id"], LAYER_CATEGORY, embedding)
                selected_cats = _select_best_nodes(cat_rows, max_distance=1.2)

                if not selected_cats:
                    # No good category match — search all episodes under domain
                    selected_cats = cat_rows[:1] if cat_rows else []

                for cat in selected_cats:
                    # Step 3: Route to best trace within this category
                    trace_rows = _vector_match_children(conn, cat["id"], LAYER_TRACE, embedding)
                    selected_traces = _select_best_nodes(trace_rows, max_distance=1.2)

                    if not selected_traces:
                        selected_traces = trace_rows[:1] if trace_rows else []

                    for trace in selected_traces:
                        # Step 4: Get episodes under this trace
                        episodes = conn.execute(
                            """
                            SELECT n.id, n.content, n.importance, n.last_accessed, v.distance
                            FROM node_vectors v
                            JOIN nodes n ON n.id = v.id
                            WHERE v.embedding MATCH ?
                                AND k = ?
                                AND n.parent_id = ?
                                AND n.layer = 'episode'
                            ORDER BY v.distance
                            """,
                            (_serialize_vector(embedding), 10, trace["id"]),
                        ).fetchall()

                        # sqlite-vec k filter happens before parent_id filter,
                        # so also try direct child lookup
                        if not episodes:
                            episodes = conn.execute(
                                """
                                SELECT n.id, n.content, n.importance, n.last_accessed
                                FROM nodes n
                                WHERE n.parent_id = ? AND n.layer = 'episode'
                                """,
                                (trace["id"],),
                            ).fetchall()
                            # Compute distances manually for these
                            for ep in episodes:
                                ep_vec_row = conn.execute(
                                    "SELECT v.distance FROM node_vectors v WHERE v.embedding MATCH ? AND k = 1 AND v.id = ?",
                                    (_serialize_vector(embedding), ep["id"]),
                                ).fetchone()
                                # Fall back: just use the episode directly
                                pass

                        for ep in episodes:
                            dist = ep["distance"] if "distance" in ep.keys() else 1.0
                            score = composite_score(dist, ep["importance"], ep["last_accessed"])
                            all_episodes.append({
                                "id": ep["id"],
                                "content": ep["content"],
                                "score": score,
                            })

            conn.close()

            # Deduplicate and rank
            seen = set()
            unique = []
            for ep in sorted(all_episodes, key=lambda x: x["score"], reverse=True):
                if ep["id"] not in seen:
                    seen.add(ep["id"])
                    unique.append(ep)
            results = unique[:5]

            if results:
                logger.info("Hierarchical routed: %d results via %s",
                           len(results), [d["label"] for d in selected_domains])
                formatted = []
                for r in results:
                    formatted = [*formatted, f"- {r['content']} (score: {r['score']:.2f})"]
                return "Retrieved memories:\n" + "\n".join(formatted)

    # Fallback to flat search
    logger.info("Falling back to flat scored search")
    results = scored_search_all_episodes(embedding, top_k=5)

    if not results:
        return "No relevant memories found."

    formatted = []
    for r in results:
        formatted = [*formatted, f"- {r['content']} (score: {r['score']:.2f})"]
    return "Retrieved memories:\n" + "\n".join(formatted)
