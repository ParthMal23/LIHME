import logging
from langchain_core.tools import tool
from app.core.embeddings import get_embedding
from app.memory.database import (
    get_memory_count,
    get_domains,
    search_within_subtree,
    search_all_episodes,
)

logger = logging.getLogger(__name__)

# Distance threshold - domains with distance above this are considered irrelevant
DOMAIN_RELEVANCE_THRESHOLD = 1.2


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

    # Step 1: Try hierarchical routing — find best matching domain(s)
    domains = get_domains()
    if domains:
        # Get embeddings for domain nodes and find closest
        from app.memory.database import get_connection, _serialize_vector
        conn = get_connection()
        domain_matches = []
        for d in domains:
            row = conn.execute(
                """
                SELECT v.distance FROM node_vectors v WHERE v.id = ?
                """,
                (d["id"],),
            ).fetchone()
            # We need to compute distance differently — query against domain vectors
            pass

        # Use vector search to find closest domains
        rows = conn.execute(
            """
            SELECT n.id, n.label, v.distance
            FROM node_vectors v
            JOIN nodes n ON n.id = v.id
            WHERE v.embedding MATCH ?
                AND k = ?
                AND n.layer = 'domain'
            ORDER BY v.distance
            """,
            (_serialize_vector(embedding), min(len(domains), 3)),
        ).fetchall()
        conn.close()

        # Route to best matching domain(s)
        relevant_domains = [r for r in rows if r["distance"] < DOMAIN_RELEVANCE_THRESHOLD]

        if relevant_domains:
            results = []
            for domain in relevant_domains:
                subtree_results = search_within_subtree(domain["id"], embedding, top_k=3)
                results = [*results, *subtree_results]

            # Sort by distance and take top 5
            results = sorted(results, key=lambda x: x["distance"])[:5]

            if results:
                logger.info("Hierarchical search hit: %d results from %d domains",
                           len(results), len(relevant_domains))
                formatted = []
                for r in results:
                    formatted = [*formatted, f"- {r['content']} (relevance: {1 - r['distance']:.2f})"]
                return "Retrieved memories:\n" + "\n".join(formatted)

    # Step 2: Fallback to flat search across all episodes
    logger.info("Falling back to flat search")
    results = search_all_episodes(embedding, top_k=5)

    if not results:
        return "No relevant memories found."

    formatted = []
    for r in results:
        formatted = [*formatted, f"- {r['content']} (relevance: {1 - r['distance']:.2f})"]
    return "Retrieved memories:\n" + "\n".join(formatted)
