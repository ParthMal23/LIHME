import logging
import math
import re

from langchain_core.tools import tool

from app.core.embeddings import get_embedding
from app.memory.synonyms import expand_query
from app.memory.database import (
    LAYER_CATEGORY,
    LAYER_TRACE,
    get_children,
    get_connection,
    get_domains,
    get_memory_count,
    rank_nodes_by_distance,
)
from app.memory.pruner import scored_search_all_episodes, scored_search_within_subtree

logger = logging.getLogger(__name__)

# Tracks episode IDs retrieved by the most recent search_memory call.
# Consumed by graph.py to update last_accessed only for memories actually used.
_last_retrieved_ids: list[int] = []


def get_and_clear_retrieved_ids() -> list[int]:
    """Return episode IDs from the last search and clear the buffer."""
    global _last_retrieved_ids
    ids = _last_retrieved_ids
    _last_retrieved_ids = []
    return ids


# If the best node at any level is farther than this, fall back to flat.
MAX_DOMAIN_DISTANCE = 1.15
RUNNER_UP_MARGIN = 0.1
DEFAULT_BEAM_WIDTH = 2
# If hierarchical routing's best score is below this, supplement with keyword search
LOW_SCORE_THRESHOLD = 0.15

# Score propagation weights — used in _route_through_domains() and tracer.py
DOMAIN_VEC_WEIGHT = 0.9
DOMAIN_LEX_WEIGHT = 0.1
CAT_BRANCH_WEIGHT = 0.55
CAT_VEC_WEIGHT = 0.35
CAT_LEX_WEIGHT = 0.10
TRACE_BRANCH_WEIGHT = 0.45
TRACE_VEC_WEIGHT = 0.40
TRACE_LEX_WEIGHT = 0.15
EP_LEAF_WEIGHT = 0.65
EP_BRANCH_WEIGHT = 0.35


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
    """Tokenize text for lexical overlap and keyword search."""
    return {token for token in re.split(r"[^a-z0-9]+", text.lower()) if len(token) >= 2}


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


def _keyword_search_episodes(query: str, limit: int = 5) -> list[dict]:
    """Text search on episode content as fallback for abbreviations and
    technical terms that embedding models handle poorly.

    Ranks by number of matching tokens first (more specific matches win),
    then by importance as tiebreaker.
    """
    tokens = _tokenize(query)
    if not tokens:
        return []
    # Filter out very common short words that match everything
    stop_words = {"is", "my", "the", "do", "to", "in", "of", "it", "me", "am", "an", "at", "on", "or", "if", "so", "no", "up", "we", "us", "be", "he", "she"}
    significant_tokens = [t for t in tokens if t not in stop_words and len(t) >= 2]
    if not significant_tokens:
        # Fall back to all tokens if everything was filtered
        significant_tokens = [t for t in tokens if len(t) >= 2]
    if not significant_tokens:
        return []
    conn = get_connection()
    # Build LIKE conditions
    conditions = []
    params = []
    for token in significant_tokens:
        conditions.append("LOWER(content) LIKE ?")
        params.append(f"%{token}%")
    where = " OR ".join(conditions)
    # Fetch more candidates than needed so we can rank by match count
    rows = conn.execute(
        f"""
        SELECT id, content, importance
        FROM nodes
        WHERE layer = 'episode' AND ({where})
        LIMIT ?
        """,
        [*params, limit * 5],
    ).fetchall()
    conn.close()
    # Score by number of matching tokens + importance
    results = []
    for r in rows:
        content_lower = r["content"].lower()
        match_count = sum(1 for t in significant_tokens if t in content_lower)
        score = (match_count / len(significant_tokens)) * 0.5 + r["importance"] * 0.5
        results.append({
            "id": r["id"],
            "content": r["content"],
            "importance": r["importance"],
            "score": round(score, 4),
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:limit]


def _rank_children(parent_id: int, layer: str, query_embedding: list[float]) -> list[dict]:
    """Rank all children of a parent at a given layer by exact L2 distance.

    Uses direct distance computation instead of sqlite-vec k-nearest search,
    which avoids the k-filter problem where relevant nodes get excluded because
    unrelated nodes from other parts of the tree are closer.
    """
    children = get_children(parent_id, layer)
    if not children:
        return []
    return rank_nodes_by_distance(children, query_embedding)


def _route_through_domains(
    query: str,
    embedding: list[float],
    selected_domains: list[dict],
) -> list[dict]:
    """Route query through selected domains -> categories -> traces -> episodes.

    Shared by search_memory and tracer to keep routing logic in one place.
    Returns a list of episode dicts with score, content, id, branch_score.
    """
    all_episodes = []

    for domain in selected_domains:
        domain_score = (
            DOMAIN_VEC_WEIGHT * _distance_to_relevance(domain["distance"])
            + DOMAIN_LEX_WEIGHT * _lexical_overlap(query, domain["label"])
        )

        cat_rows = _rank_children(domain["id"], LAYER_CATEGORY, embedding)
        selected_cats = _select_beam_nodes(cat_rows, max_distance=1.2)
        if not selected_cats and cat_rows and cat_rows[0]["distance"] <= 1.35:
            selected_cats = [dict(cat_rows[0])]

        for cat in selected_cats:
            category_score = (
                CAT_BRANCH_WEIGHT * domain_score
                + CAT_VEC_WEIGHT * _distance_to_relevance(cat["distance"])
                + CAT_LEX_WEIGHT * _lexical_overlap(query, cat["label"])
            )

            trace_rows = _rank_children(cat["id"], LAYER_TRACE, embedding)
            selected_traces = _select_beam_nodes(trace_rows, max_distance=1.2)
            if not selected_traces and trace_rows and trace_rows[0]["distance"] <= 1.35:
                selected_traces = [dict(trace_rows[0])]

            for trace in selected_traces:
                trace_score = (
                    TRACE_BRANCH_WEIGHT * category_score
                    + TRACE_VEC_WEIGHT * _distance_to_relevance(trace["distance"])
                    + TRACE_LEX_WEIGHT * _lexical_overlap(query, trace["label"])
                )
                episodes = scored_search_within_subtree(trace["id"], embedding, top_k=5)
                for ep in episodes:
                    score = EP_LEAF_WEIGHT * ep["score"] + EP_BRANCH_WEIGHT * trace_score
                    all_episodes.append(
                        {
                            "id": ep["id"],
                            "content": ep["content"],
                            "score": score,
                            "branch_score": trace_score,
                        }
                    )

    # Deduplicate and rank
    seen = set()
    unique = []
    for ep in sorted(all_episodes, key=lambda x: x["score"], reverse=True):
        if ep["id"] in seen:
            continue
        seen.add(ep["id"])
        unique.append(ep)
    return unique[:5]


# Width used when the first beam pass returns low-confidence results
WIDE_BEAM_WIDTH = 5


@tool
async def search_memory(query: str) -> str:
    """Search long-term memory for facts about the user relevant to the current query.

    Use this when the user asks something that might relate to previously shared
    information, or when you need context about the user to give a personalized answer.

    Args:
        query: The search query describing what information you are looking for.
    """
    global _last_retrieved_ids
    _last_retrieved_ids = []

    count = get_memory_count()
    if count == 0:
        return "No memories stored yet."

    expanded = expand_query(query)
    embedding = await get_embedding(expanded)

    domains = get_domains()
    if domains:
        domain_rows = rank_nodes_by_distance(domains, embedding)
        domain_beam = max(2, min(math.ceil(len(domains) * 0.3), 5))
        selected_domains = _select_beam_nodes(domain_rows, beam_width=domain_beam)
        results = _route_through_domains(query, embedding, selected_domains)

        # If results are low confidence, retry with a wider beam
        if not results or results[0]["score"] < LOW_SCORE_THRESHOLD:
            wide_domains = _select_beam_nodes(
                domain_rows, beam_width=WIDE_BEAM_WIDTH, margin=0.25
            )
            extra_domains = [d for d in wide_domains if d["id"] not in {s["id"] for s in selected_domains}]
            if extra_domains:
                wide_results = _route_through_domains(query, embedding, wide_domains)
                existing_ids = {r["id"] for r in results}
                for r in wide_results:
                    if r["id"] not in existing_ids:
                        results.append(r)
                        existing_ids.add(r["id"])
                results = sorted(results, key=lambda x: x["score"], reverse=True)[:5]

        # Supplement with keyword search as final fallback
        if not results or results[0]["score"] < LOW_SCORE_THRESHOLD:
            keyword_hits = _keyword_search_episodes(query)
            by_id = {r["id"]: r for r in results}
            for hit in keyword_hits:
                if hit["id"] not in by_id or hit["score"] > by_id[hit["id"]]["score"]:
                    by_id[hit["id"]] = hit
            results = sorted(by_id.values(), key=lambda x: x["score"], reverse=True)[:5]

        if results:
            _last_retrieved_ids = [r["id"] for r in results]
            logger.info(
                "Hierarchical routed: %d results via %s",
                len(results),
                [d["label"] for d in selected_domains],
            )
            formatted = [f"- {r['content']} (score: {r['score']:.2f})" for r in results]
            return "Retrieved memories:\n" + "\n".join(formatted)

    logger.info("Falling back to flat scored search")
    results = scored_search_all_episodes(embedding, top_k=5)

    keyword_hits = _keyword_search_episodes(query)
    by_id = {r["id"]: r for r in results}
    for hit in keyword_hits:
        if hit["id"] not in by_id or hit["score"] > by_id[hit["id"]]["score"]:
            by_id[hit["id"]] = hit
    results = sorted(by_id.values(), key=lambda x: x["score"], reverse=True)[:5]

    if not results:
        return "No relevant memories found."

    _last_retrieved_ids = [r["id"] for r in results]
    formatted = [f"- {r['content']} (score: {r['score']:.2f})" for r in results]
    return "Retrieved memories:\n" + "\n".join(formatted)
