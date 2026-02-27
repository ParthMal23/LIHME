"""Iteration 5: Retrieval Tracing — full hierarchical routing visualization."""

import logging
from app.core.embeddings import get_embedding
from app.memory.database import (
    get_connection,
    get_memory_count,
    get_domains,
    _serialize_vector,
    LAYER_CATEGORY,
    LAYER_TRACE,
)
from app.memory.pruner import composite_score
from app.agent.tools import _select_best_nodes, _vector_match_children, MAX_DOMAIN_DISTANCE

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

    embedding = await get_embedding(query)
    add_step("embed_query", detail=f"Generated 768-dim embedding for: \"{query}\"")

    domains = get_domains()
    add_step("scan_domains", detail=f"Found {len(domains)} domain nodes",
             domains=[{"id": d["id"], "label": d["label"]} for d in domains])

    route = "flat_fallback"
    final_results = []

    if domains:
        conn = get_connection()

        # Level 1: Domain routing
        domain_rows = conn.execute(
            """
            SELECT n.id, n.label, v.distance
            FROM node_vectors v JOIN nodes n ON n.id = v.id
            WHERE v.embedding MATCH ? AND k = ? AND n.layer = 'domain'
            ORDER BY v.distance
            """,
            (_serialize_vector(embedding), min(len(domains) * 5, 50)),
        ).fetchall()

        all_candidates = [{"id": r["id"], "label": r["label"], "distance": round(r["distance"], 4)} for r in domain_rows]
        selected_domains = _select_best_nodes(domain_rows)
        selected_info = [{"id": r["id"], "label": r["label"], "distance": round(r["distance"], 4)} for r in selected_domains]

        add_step("select_domain",
                 detail=f"Best: \"{selected_info[0]['label']}\" (dist: {selected_info[0]['distance']})" if selected_info else "No domain close enough",
                 candidates=all_candidates, selected=selected_info, max_distance=MAX_DOMAIN_DISTANCE)

        if selected_domains:
            route = "hierarchical"
            all_episodes = []

            for domain in selected_domains:
                # Level 2: Category routing
                cat_rows = _vector_match_children(conn, domain["id"], LAYER_CATEGORY, embedding)
                cat_candidates = [{"id": r["id"], "label": r["label"], "distance": round(r["distance"], 4)} for r in cat_rows]
                selected_cats = _select_best_nodes(cat_rows, max_distance=1.2)
                if not selected_cats and cat_rows:
                    selected_cats = [cat_rows[0]]
                cat_selected_info = [{"id": r["id"], "label": r["label"], "distance": round(r["distance"], 4)} for r in selected_cats]

                add_step("select_category",
                         domain_label=domain["label"], domain_id=domain["id"],
                         detail=f"Best category in \"{domain['label']}\": \"{cat_selected_info[0]['label']}\"" if cat_selected_info else "No categories",
                         candidates=cat_candidates, selected=cat_selected_info)

                for cat in selected_cats:
                    # Level 3: Trace routing
                    trace_rows = _vector_match_children(conn, cat["id"], LAYER_TRACE, embedding)
                    trace_candidates = [{"id": r["id"], "label": r["label"], "distance": round(r["distance"], 4)} for r in trace_rows]
                    selected_traces = _select_best_nodes(trace_rows, max_distance=1.2)
                    if not selected_traces and trace_rows:
                        selected_traces = [trace_rows[0]]
                    trace_selected_info = [{"id": r["id"], "label": r["label"], "distance": round(r["distance"], 4)} for r in selected_traces]

                    add_step("select_trace",
                             category_label=cat["label"], category_id=cat["id"],
                             detail=f"Best trace in \"{cat['label']}\": \"{trace_selected_info[0]['label']}\"" if trace_selected_info else "No traces",
                             candidates=trace_candidates, selected=trace_selected_info)

                    for trace in selected_traces:
                        # Level 4: Get episodes
                        episodes = conn.execute(
                            "SELECT id, content, importance, last_accessed FROM nodes WHERE parent_id = ? AND layer = 'episode'",
                            (trace["id"],),
                        ).fetchall()

                        ep_results = []
                        for ep in episodes:
                            # Get vector distance for this episode
                            vrow = conn.execute(
                                "SELECT v.distance FROM node_vectors v WHERE v.embedding MATCH ? AND k = 50",
                                (_serialize_vector(embedding),),
                            ).fetchall()
                            dist = 1.0
                            for vr in vrow:
                                # Find the row matching our episode ID... sqlite-vec doesn't filter by id in MATCH
                                pass
                            # Simpler: direct vector search and filter
                            all_vecs = conn.execute(
                                "SELECT v.id, v.distance FROM node_vectors v WHERE v.embedding MATCH ? AND k = 100 ORDER BY v.distance",
                                (_serialize_vector(embedding),),
                            ).fetchall()
                            for av in all_vecs:
                                if av["id"] == ep["id"]:
                                    dist = av["distance"]
                                    break

                            score = composite_score(dist, ep["importance"], ep["last_accessed"])
                            path = _get_ancestor_chain(conn, ep["id"])
                            ep_results.append({
                                "id": ep["id"],
                                "content": ep["content"],
                                "importance": ep["importance"],
                                "distance": round(dist, 4),
                                "score": round(score, 4),
                                "path": path,
                            })

                        add_step("retrieve_episodes",
                                 trace_label=trace["label"], trace_id=trace["id"],
                                 detail=f"Found {len(ep_results)} episode(s) under trace \"{trace['label']}\"",
                                 hits=sorted(ep_results, key=lambda x: x["score"], reverse=True))

                        all_episodes.extend(ep_results)

            # Deduplicate and rank
            seen = set()
            unique = []
            for ep in sorted(all_episodes, key=lambda x: x["score"], reverse=True):
                if ep["id"] not in seen:
                    seen.add(ep["id"])
                    unique.append(ep)
            ranked = unique[:5]

            add_step("rank_results",
                     detail=f"Top {len(ranked)} result(s) from {len(selected_domains)} domain(s)",
                     results=ranked)
            final_results = ranked

        conn.close()

    if route == "flat_fallback":
        add_step("flat_fallback", detail="No domain matched -- searching all episodes directly")
        conn = get_connection()
        rows = conn.execute(
            "SELECT n.id, n.content, n.importance, n.last_accessed, v.distance FROM node_vectors v JOIN nodes n ON n.id = v.id WHERE v.embedding MATCH ? AND k = 25 AND n.layer = 'episode' ORDER BY v.distance",
            (_serialize_vector(embedding),),
        ).fetchall()
        flat_results = []
        for row in rows:
            score = composite_score(row["distance"], row["importance"], row["last_accessed"])
            path = _get_ancestor_chain(conn, row["id"])
            flat_results.append({"id": row["id"], "content": row["content"], "importance": row["importance"],
                                 "distance": round(row["distance"], 4), "score": round(score, 4), "path": path})
        conn.close()
        ranked = sorted(flat_results, key=lambda x: x["score"], reverse=True)[:5]
        add_step("rank_results", detail=f"Ranked {len(flat_results)} episodes by composite score", results=ranked)
        final_results = ranked

    return {"query": query, "steps": steps, "final_results": final_results, "route": route}
