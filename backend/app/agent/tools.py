import logging
import re

from langchain_core.tools import tool

from app.core.embeddings import get_embedding
from app.memory.database import (
    LAYER_CATEGORY,
    LAYER_TRACE,
    _serialize_vector,
    get_children,
    get_domains,
    get_memory_count,
)
from app.memory.pruner import scored_search_all_episodes, scored_search_within_subtree

logger = logging.getLogger(__name__)

# If the best node at any level is farther than this, fall back to flat.
MAX_DOMAIN_DISTANCE = 1.15
RUNNER_UP_MARGIN = 0.1
DEFAULT_BEAM_WIDTH = 2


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


def _distance_to_relevance(distance: float) -> float:
    """Convert a lower vector distance into a higher bounded relevance score."""
    return max(0.0, min(1.0, 1.0 - distance))


def _tokenize(text: str) -> set[str]:
    """Tokenize text for simple lexical overlap scoring."""
    return {token for token in re.split(r"[^a-z0-9]+", text.lower()) if len(token) > 2}


def _lexical_overlap(query: str, label: str) -> float:
    """Return a bounded lexical overlap score between query and label."""
    query_tokens = _tokenize(query)
    label_tokens = _tokenize(label.replace("_", " "))
    if not query_tokens or not label_tokens:
        return 0.0
    return len(query_tokens & label_tokens) / len(label_tokens)


def _select_beam_nodes(
    rows: list,
    beam_width: int = DEFAULT_BEAM_WIDTH,
    max_distance: float = MAX_DOMAIN_DISTANCE,
    margin: float = 0.18,
) -> list[dict]:
    """Keep a compact set of plausible nodes instead of one hard branch."""
    if not rows:
        return []

    best_distance = rows[0]["distance"]
    selected: list[dict] = []
    for row in rows:
        if row["distance"] > max_distance:
            continue
        if selected and row["distance"] - best_distance > margin:
            continue
        selected.append(dict(row))
        if len(selected) >= beam_width:
            break
    return selected


def _vector_match_children(conn, parent_id: int, layer: str, query_embedding: list[float]) -> list[dict]:
    """Vector-match children of a parent at a given layer. Returns sorted by distance."""
    children = get_children(parent_id, layer)
    if not children:
        return []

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

        selected_domains = _select_beam_nodes(domain_rows)
        all_episodes = []

        for domain in selected_domains:
            domain_score = 0.9 * _distance_to_relevance(domain["distance"]) + 0.1 * _lexical_overlap(query, domain["label"])
            cat_rows = _vector_match_children(conn, domain["id"], LAYER_CATEGORY, embedding)
            selected_cats = _select_beam_nodes(cat_rows, max_distance=1.2)
            if not selected_cats and cat_rows and cat_rows[0]["distance"] <= 1.35:
                selected_cats = [dict(cat_rows[0])]

            for cat in selected_cats:
                category_score = (
                    0.55 * domain_score
                    + 0.35 * _distance_to_relevance(cat["distance"])
                    + 0.10 * _lexical_overlap(query, cat["label"])
                )
                trace_rows = _vector_match_children(conn, cat["id"], LAYER_TRACE, embedding)
                selected_traces = _select_beam_nodes(trace_rows, max_distance=1.2)
                if not selected_traces and trace_rows and trace_rows[0]["distance"] <= 1.35:
                    selected_traces = [dict(trace_rows[0])]

                for trace in selected_traces:
                    trace_score = (
                        0.45 * category_score
                        + 0.40 * _distance_to_relevance(trace["distance"])
                        + 0.15 * _lexical_overlap(query, trace["label"])
                    )
                    episodes = scored_search_within_subtree(trace["id"], embedding, top_k=5)
                    for ep in episodes:
                        score = 0.65 * ep["score"] + 0.35 * trace_score
                        all_episodes.append(
                            {
                                "id": ep["id"],
                                "content": ep["content"],
                                "score": score,
                                "branch_score": trace_score,
                            }
                        )

        conn.close()

        seen = set()
        unique = []
        for ep in sorted(all_episodes, key=lambda x: x["score"], reverse=True):
            if ep["id"] in seen:
                continue
            seen.add(ep["id"])
            unique.append(ep)
        results = unique[:5]

        if results:
            logger.info(
                "Hierarchical routed with beam search: %d results via %s",
                len(results),
                [d["label"] for d in selected_domains],
            )
            formatted = [f"- {r['content']} (score: {r['score']:.2f})" for r in results]
            return "Retrieved memories:\n" + "\n".join(formatted)

    logger.info("Falling back to flat scored search")
    results = scored_search_all_episodes(embedding, top_k=5)

    if not results:
        return "No relevant memories found."

    formatted = [f"- {r['content']} (score: {r['score']:.2f})" for r in results]
    return "Retrieved memories:\n" + "\n".join(formatted)
