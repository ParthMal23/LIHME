"""Iteration 6: Retrieval tracing aligned with beam-based hierarchical routing."""

import logging
import math

from app.agent.tools import (
    CAT_BRANCH_WEIGHT,
    CAT_LEX_WEIGHT,
    CAT_VEC_WEIGHT,
    DEFAULT_BEAM_WIDTH,
    DOMAIN_LEX_WEIGHT,
    DOMAIN_VEC_WEIGHT,
    EP_BRANCH_WEIGHT,
    EP_LEAF_WEIGHT,
    LOW_SCORE_THRESHOLD,
    MAX_DOMAIN_DISTANCE,
    TRACE_BRANCH_WEIGHT,
    TRACE_LEX_WEIGHT,
    TRACE_VEC_WEIGHT,
    WIDE_BEAM_WIDTH,
    _distance_to_relevance,
    _keyword_search_episodes,
    _lexical_overlap,
    _rank_children,
    _select_beam_nodes,
)
from app.core.embeddings import get_embedding
from app.memory.synonyms import expand_query
from app.memory.database import (
    LAYER_CATEGORY,
    LAYER_TRACE,
    _serialize_vector,
    get_connection,
    get_domains,
    get_memory_count,
    rank_nodes_by_distance,
)
from app.memory.pruner import composite_score, scored_search_within_subtree

logger = logging.getLogger(__name__)


def _get_ancestor_chain(conn, node_id: int) -> list[int]:
    """Walk up from a node to root, return list of all ancestor IDs (inclusive)."""
    chain = [node_id]
    current = node_id
    while True:
        row = conn.execute("SELECT parent_id FROM nodes WHERE id = ?", (current,)).fetchone()
        if not row or row["parent_id"] is None:
            break
        chain.append(row["parent_id"])
        current = row["parent_id"]
    return chain


async def trace_retrieval(query: str) -> dict:
    """Trace the full domain -> category -> trace -> episode routing."""
    steps = []
    step_num = 0

    def add_step(action: str, **kwargs):
        nonlocal step_num
        step_num += 1
        steps.append({"step": step_num, "action": action, **kwargs})

    count = get_memory_count()
    add_step("check_memories", count=count)
    if count == 0:
        return {"query": query, "steps": steps, "final_results": [], "route": "none"}

    expanded = expand_query(query)
    if expanded != query:
        add_step("expand_query", original=query, expanded=expanded,
                 detail=f"Query expanded from {len(query.split())} to {len(expanded.split())} tokens")
    embedding = await get_embedding(expanded)
    add_step("embed_query", detail=f'Generated 768-dim embedding for: "{expanded}"')

    domains = get_domains()
    add_step(
        "scan_domains",
        detail=f"Found {len(domains)} domain nodes",
        domains=[{"id": d["id"], "label": d["label"]} for d in domains],
    )

    route = "flat_fallback"
    final_results = []

    if domains:
        conn = get_connection()
        # Rank ALL domains by exact distance (no k-filter problem)
        domain_rows = rank_nodes_by_distance(domains, embedding)

        all_candidates = [
            {
                "id": r["id"],
                "label": r["label"],
                "distance": round(r["distance"], 4),
                "relevance": round(_distance_to_relevance(r["distance"]), 4),
            }
            for r in domain_rows
        ]
        domain_beam = max(2, min(math.ceil(len(domains) * 0.3), 5))
        selected_domains = _select_beam_nodes(domain_rows, beam_width=domain_beam)
        selected_info = [
            {
                "id": r["id"],
                "label": r["label"],
                "distance": round(r["distance"], 4),
                "relevance": round(_distance_to_relevance(r["distance"]), 4),
            }
            for r in selected_domains
        ]

        add_step(
            "select_domain",
            detail=f"Selected {len(selected_info)} domain candidate(s)" if selected_info else "No domain close enough",
            candidates=all_candidates,
            selected=selected_info,
            max_distance=MAX_DOMAIN_DISTANCE,
            beam_width=domain_beam,
        )

        if selected_domains:
            route = "hierarchical_beam"
            all_episodes = []

            for domain in selected_domains:
                domain_score = DOMAIN_VEC_WEIGHT * _distance_to_relevance(domain["distance"]) + DOMAIN_LEX_WEIGHT * _lexical_overlap(query, domain["label"])
                cat_rows = _rank_children(domain["id"], LAYER_CATEGORY, embedding)
                cat_candidates = [
                    {
                        "id": r["id"],
                        "label": r["label"],
                        "distance": round(r["distance"], 4),
                        "relevance": round(_distance_to_relevance(r["distance"]), 4),
                    }
                    for r in cat_rows
                ]
                selected_cats = _select_beam_nodes(cat_rows, beam_width=DEFAULT_BEAM_WIDTH, max_distance=1.2)
                if not selected_cats and cat_rows and cat_rows[0]["distance"] <= 1.35:
                    selected_cats = [dict(cat_rows[0])]

                add_step(
                    "select_category",
                    domain_label=domain["label"],
                    domain_id=domain["id"],
                    detail=f'Selected {len(selected_cats)} category candidate(s) under "{domain["label"]}"',
                    candidates=cat_candidates,
                    selected=[
                        {
                            "id": r["id"],
                            "label": r["label"],
                            "distance": round(r["distance"], 4),
                            "relevance": round(_distance_to_relevance(r["distance"]), 4),
                        }
                        for r in selected_cats
                    ],
                )

                for cat in selected_cats:
                    category_score = (
                        CAT_BRANCH_WEIGHT * domain_score
                        + CAT_VEC_WEIGHT * _distance_to_relevance(cat["distance"])
                        + CAT_LEX_WEIGHT * _lexical_overlap(query, cat["label"])
                    )
                    trace_rows = _rank_children(cat["id"], LAYER_TRACE, embedding)
                    trace_candidates = [
                        {
                            "id": r["id"],
                            "label": r["label"],
                            "distance": round(r["distance"], 4),
                            "relevance": round(_distance_to_relevance(r["distance"]), 4),
                        }
                        for r in trace_rows
                    ]
                    selected_traces = _select_beam_nodes(trace_rows, beam_width=DEFAULT_BEAM_WIDTH, max_distance=1.2)
                    if not selected_traces and trace_rows and trace_rows[0]["distance"] <= 1.35:
                        selected_traces = [dict(trace_rows[0])]

                    add_step(
                        "select_trace",
                        category_label=cat["label"],
                        category_id=cat["id"],
                        detail=f'Selected {len(selected_traces)} trace candidate(s) under "{cat["label"]}"',
                        candidates=trace_candidates,
                        selected=[
                            {
                                "id": r["id"],
                                "label": r["label"],
                                "distance": round(r["distance"], 4),
                                "relevance": round(_distance_to_relevance(r["distance"]), 4),
                            }
                            for r in selected_traces
                        ],
                    )

                    for trace in selected_traces:
                        trace_score = (
                            TRACE_BRANCH_WEIGHT * category_score
                            + TRACE_VEC_WEIGHT * _distance_to_relevance(trace["distance"])
                            + TRACE_LEX_WEIGHT * _lexical_overlap(query, trace["label"])
                        )
                        episodes = scored_search_within_subtree(trace["id"], embedding, top_k=5)

                        ep_results = []
                        for ep in episodes:
                            final_score = EP_LEAF_WEIGHT * ep["score"] + EP_BRANCH_WEIGHT * trace_score
                            path = _get_ancestor_chain(conn, ep["id"])
                            ep_results.append(
                                {
                                    "id": ep["id"],
                                    "content": ep["content"],
                                    "importance": ep["importance"],
                                    "distance": round(ep["distance"], 4),
                                    "leaf_score": round(ep["score"], 4),
                                    "branch_score": round(trace_score, 4),
                                    "score": round(final_score, 4),
                                    "path": path,
                                }
                            )

                        add_step(
                            "retrieve_episodes",
                            trace_label=trace["label"],
                            trace_id=trace["id"],
                            detail=f'Found {len(ep_results)} episode(s) under trace "{trace["label"]}"',
                            hits=sorted(ep_results, key=lambda x: x["score"], reverse=True),
                        )

                        all_episodes.extend(ep_results)

            seen = set()
            unique = []
            for ep in sorted(all_episodes, key=lambda x: x["score"], reverse=True):
                if ep["id"] in seen:
                    continue
                seen.add(ep["id"])
                unique.append(ep)
            ranked = unique[:5]

            # Wide-beam retry when first pass scores are too low
            if not ranked or ranked[0]["score"] < LOW_SCORE_THRESHOLD:
                wide_domains = _select_beam_nodes(
                    domain_rows, beam_width=WIDE_BEAM_WIDTH, margin=0.25
                )
                extra_domains = [d for d in wide_domains if d["id"] not in {s["id"] for s in selected_domains}]
                if extra_domains:
                    add_step(
                        "wide_beam_retry",
                        detail=f"Low confidence; retrying with {len(wide_domains)} domains (was {len(selected_domains)})",
                        selected=[{"id": d["id"], "label": d["label"], "distance": round(d["distance"], 4)} for d in wide_domains],
                    )
                    for domain in extra_domains:
                        domain_score = DOMAIN_VEC_WEIGHT * _distance_to_relevance(domain["distance"]) + DOMAIN_LEX_WEIGHT * _lexical_overlap(query, domain["label"])
                        cat_rows = _rank_children(domain["id"], LAYER_CATEGORY, embedding)
                        selected_cats = _select_beam_nodes(cat_rows, beam_width=DEFAULT_BEAM_WIDTH, max_distance=1.2)
                        if not selected_cats and cat_rows and cat_rows[0]["distance"] <= 1.35:
                            selected_cats = [dict(cat_rows[0])]
                        for cat in selected_cats:
                            category_score = CAT_BRANCH_WEIGHT * domain_score + CAT_VEC_WEIGHT * _distance_to_relevance(cat["distance"]) + CAT_LEX_WEIGHT * _lexical_overlap(query, cat["label"])
                            trace_rows = _rank_children(cat["id"], LAYER_TRACE, embedding)
                            selected_traces = _select_beam_nodes(trace_rows, beam_width=DEFAULT_BEAM_WIDTH, max_distance=1.2)
                            if not selected_traces and trace_rows and trace_rows[0]["distance"] <= 1.35:
                                selected_traces = [dict(trace_rows[0])]
                            for trace in selected_traces:
                                trace_score = TRACE_BRANCH_WEIGHT * category_score + TRACE_VEC_WEIGHT * _distance_to_relevance(trace["distance"]) + TRACE_LEX_WEIGHT * _lexical_overlap(query, trace["label"])
                                episodes = scored_search_within_subtree(trace["id"], embedding, top_k=5)
                                for ep in episodes:
                                    final_score = EP_LEAF_WEIGHT * ep["score"] + EP_BRANCH_WEIGHT * trace_score
                                    path = _get_ancestor_chain(conn, ep["id"])
                                    all_episodes.append({
                                        "id": ep["id"], "content": ep["content"],
                                        "importance": ep["importance"], "distance": round(ep["distance"], 4),
                                        "leaf_score": round(ep["score"], 4), "branch_score": round(trace_score, 4),
                                        "score": round(final_score, 4), "path": path,
                                    })
                    seen2 = set()
                    ranked = []
                    for ep in sorted(all_episodes, key=lambda x: x["score"], reverse=True):
                        if ep["id"] not in seen2:
                            seen2.add(ep["id"])
                            ranked.append(ep)
                        if len(ranked) >= 5:
                            break

            # Supplement with keyword search as final fallback
            if not ranked or ranked[0]["score"] < LOW_SCORE_THRESHOLD:
                keyword_hits = _keyword_search_episodes(query)
                by_id = {r["id"]: r for r in ranked}
                for hit in keyword_hits:
                    if hit["id"] not in by_id or hit["score"] > by_id[hit["id"]]["score"]:
                        path = _get_ancestor_chain(conn, hit["id"])
                        by_id[hit["id"]] = {
                            **hit, "distance": 0.0, "leaf_score": hit["score"],
                            "branch_score": 0.0, "path": path,
                        }
                ranked = sorted(by_id.values(), key=lambda x: x["score"], reverse=True)[:5]
                add_step("keyword_fallback", detail=f"Supplemented with keyword search ({len(keyword_hits)} hit(s))")

            add_step(
                "rank_results",
                detail=f"Top {len(ranked)} result(s) from {len(selected_domains)} domain candidate(s)",
                results=ranked,
            )
            final_results = ranked

        conn.close()

    if route == "flat_fallback":
        add_step("flat_fallback", detail="No domain matched; searching all episodes directly")
        conn = get_connection()
        rows = conn.execute(
            """
            SELECT n.id, n.content, n.importance, n.last_accessed, v.distance
            FROM node_vectors v
            JOIN nodes n ON n.id = v.id
            WHERE v.embedding MATCH ? AND k = 25 AND n.layer = 'episode'
            ORDER BY v.distance
            """,
            (_serialize_vector(embedding),),
        ).fetchall()
        flat_results = []
        for row in rows:
            score = composite_score(row["distance"], row["importance"], row["last_accessed"])
            path = _get_ancestor_chain(conn, row["id"])
            flat_results.append(
                {
                    "id": row["id"],
                    "content": row["content"],
                    "importance": row["importance"],
                    "distance": round(row["distance"], 4),
                    "score": round(score, 4),
                    "path": path,
                }
            )
        # Also supplement flat fallback with keyword search
        keyword_hits = _keyword_search_episodes(query)
        by_id = {r["id"]: r for r in flat_results}
        for hit in keyword_hits:
            if hit["id"] not in by_id or hit["score"] > by_id[hit["id"]]["score"]:
                path = _get_ancestor_chain(conn, hit["id"])
                by_id[hit["id"]] = {
                    **hit,
                    "distance": 0.0,
                    "path": path,
                }

        conn.close()
        ranked = sorted(by_id.values(), key=lambda x: x["score"], reverse=True)[:5]
        add_step("rank_results", detail=f"Ranked {len(flat_results)} episodes by composite score", results=ranked)
        final_results = ranked

    return {"query": query, "steps": steps, "final_results": final_results, "route": route}
