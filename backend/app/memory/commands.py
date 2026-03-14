"""Slash-command support for direct memory management.

Commands bypass the LLM gate and extraction LLM entirely.
The user's text is stored/updated/deleted as-is.

For /remember (new memories), the LLM is used ONLY for tree placement —
deciding which domain/category/trace the fact belongs under.

Supported commands:
    /remember <fact>  — Store a fact. If similar memory exists, update it.
    /update <fact>    — Update an existing memory. Error if not found.
    /delete <query>   — Delete the closest matching memory.
    /recall <query>   — Search memories and return results.
"""

import json
import logging
import re

import httpx

from app.core.config import CHAT_MODEL, OLLAMA_BASE_URL
from app.core.embeddings import get_embedding
from app.memory.canonical import (
    canonicalize_attribute,
    canonicalize_entity,
    canonicalize_value,
    canonicalize_value_type,
    infer_metadata_from_memory,
    is_single_valued_attribute,
    normalize_label,
)
from app.memory.database import (
    find_episode_by_metadata,
    get_connection,
    get_memory_count,
    insert_episode,
    refresh_ancestor_chain,
    remove_memory,
    search_all_episodes,
    update_node_content,
)
from app.memory.tracer import trace_retrieval

logger = logging.getLogger(__name__)

COMMAND_PATTERN = re.compile(
    r"^/(remember|update|delete|recall)\s+(.+)", re.IGNORECASE | re.DOTALL
)

STRONG_MATCH_THRESHOLD = 0.15


def parse_command(message: str) -> tuple[str, str] | None:
    """Parse a slash command from the message.

    Returns (command, argument) or None if not a command.
    """
    match = COMMAND_PATTERN.match(message.strip())
    if not match:
        return None
    return match.group(1).lower(), match.group(2).strip()


# ---------------------------------------------------------------------------
# Tree snapshot for LLM placement
# ---------------------------------------------------------------------------

def _get_tree_snapshot() -> str:
    """Build a compact text representation of the current H-MEM tree."""
    conn = get_connection()
    domains = conn.execute(
        "SELECT id, label FROM nodes WHERE layer='domain' ORDER BY label"
    ).fetchall()

    lines = []
    for d in domains:
        cats = conn.execute(
            "SELECT id, label FROM nodes WHERE layer='category' AND parent_id=? ORDER BY label",
            (d["id"],),
        ).fetchall()
        for c in cats:
            traces = conn.execute(
                "SELECT id, label FROM nodes WHERE layer='trace' AND parent_id=? ORDER BY label",
                (c["id"],),
            ).fetchall()
            trace_labels = ", ".join(t["label"] for t in traces) if traces else "(empty)"
            lines.append(f"{d['label']} > {c['label']} > [{trace_labels}]")
    conn.close()
    return "\n".join(lines)


PLACEMENT_PROMPT = """You are a memory classification engine. Given a personal fact and the current memory tree structure, decide where to store it.

CURRENT TREE (domain > category > [traces]):
{tree}

FACT TO STORE: {fact}

Return ONLY compact JSON with these fields:
- "domain": Pick an existing domain, or suggest a new one if none fit.
- "category": Pick an existing category under that domain, or suggest a new one.
- "trace": Pick an existing trace, or suggest a new one. This is the specific topic.
- "entity": The main subject (e.g. "user", "father", "pritul"). Use "user" for facts about the user.
- "attribute": The specific property (e.g. "name", "cgpa", "favorite_food").
- "value": The value being stored (e.g. "8.7", "Pritul", "Python").
- "single_valued": true if this attribute normally has only one value per entity (e.g. name, cgpa, birthday).

Rules:
- PREFER existing tree paths over creating new ones.
- For family/friends, always use domain "relationships".
- For academic facts, always use domain "education".
- For hobbies/favorites, use "preferences" or "lifestyle".
- Output ONLY the JSON object, nothing else."""


async def _classify_placement(fact: str) -> dict:
    """Ask the LLM where in the tree this fact should be placed."""
    tree = _get_tree_snapshot()
    prompt = PLACEMENT_PROMPT.format(tree=tree, fact=fact)

    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": CHAT_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0},
            },
            timeout=180.0,
        )
        response.raise_for_status()
        raw = response.json()["response"]

    # Parse JSON response
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass

    # Fallback: extract JSON from text
    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass

    logger.warning("Placement LLM returned unparseable response: %s", raw[:200])
    return {}


def _normalize_placement(placement: dict, fact: str) -> dict:
    """Normalize and fill in missing fields from LLM placement response."""
    entity = canonicalize_entity(str(placement.get("entity", ""))) or ""
    attribute = canonicalize_attribute(str(placement.get("attribute", ""))) or ""
    value = canonicalize_value(str(placement.get("value", ""))) or ""
    value_type = canonicalize_value_type(str(placement.get("value_type", ""))) or ""
    single_valued = bool(placement.get("single_valued", False)) or is_single_valued_attribute(attribute)

    # Fall back to inference if LLM missed fields
    if not entity or not attribute:
        inferred = infer_metadata_from_memory(fact)
        entity = entity or inferred["entity"]
        attribute = attribute or inferred["attribute"]
        value = value or inferred["value_text"]
        value_type = value_type or inferred["value_type"]
        single_valued = single_valued or inferred["single_valued"]

    domain = normalize_label(str(placement.get("domain", "other"))) or "other"
    category = normalize_label(str(placement.get("category", "general"))) or "general"
    trace = normalize_label(str(placement.get("trace", "misc"))) or "misc"

    return {
        "domain": domain,
        "category": category,
        "trace": trace,
        "entity": entity,
        "attribute": attribute,
        "value": value,
        "value_type": value_type,
        "single_valued": single_valued,
    }


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------

async def _find_similar_episodes(query: str) -> list[dict]:
    """Find existing episodes matching a query using trace retrieval.

    Uses the full retrieval pipeline (hierarchical beam + fallbacks)
    so typos and fuzzy queries still find the right memories.
    """
    if get_memory_count() == 0:
        return []

    trace_result = await trace_retrieval(query)
    results = trace_result.get("final_results", [])
    if not results:
        return []

    conn = get_connection()
    episodes = []
    for r in results:
        row = conn.execute(
            "SELECT * FROM nodes WHERE id = ? AND layer = 'episode'",
            (r["id"],),
        ).fetchone()
        if row:
            episodes.append({**dict(row), "score": r["score"], "match_source": "retrieval"})
    conn.close()
    return episodes


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

async def handle_remember(fact: str) -> dict:
    """Store a fact. If a similar memory exists, update it instead."""
    if len(fact.split()) < 2:
        return {"action": "error", "reply": "Please provide a complete fact to remember."}

    # Step 1: Ask LLM for tree placement
    placement_raw = await _classify_placement(fact)
    placement = _normalize_placement(placement_raw, fact)
    domain = placement["domain"]
    category = placement["category"]
    trace = placement["trace"]
    entity = placement["entity"]
    attribute = placement["attribute"]
    single_valued = placement["single_valued"]

    logger.info(
        "Command /remember placement: %s > %s > %s (entity=%s, attr=%s, single=%s)",
        domain, category, trace, entity, attribute, single_valued,
    )

    # Step 2: Check for existing memory to update
    embedding = await get_embedding(fact)

    # 2a: Metadata match (exact entity+attribute, any domain)
    existing_by_metadata = []
    if entity and attribute:
        existing_by_metadata = find_episode_by_metadata(domain, entity, attribute)
        if not existing_by_metadata:
            conn = get_connection()
            rows = conn.execute(
                "SELECT * FROM nodes WHERE layer='episode' AND entity=? AND attribute=?",
                (entity, attribute),
            ).fetchall()
            conn.close()
            existing_by_metadata = [dict(r) for r in rows]

    # 2b: Trace retrieval (handles typos, synonyms, fuzzy matching)
    existing_by_retrieval = await _find_similar_episodes(fact)
    top_retrieval = existing_by_retrieval[0] if existing_by_retrieval else None

    # 2c: Embedding similarity (direct vector search)
    existing_by_embedding = []
    if get_memory_count() > 0:
        similar = search_all_episodes(embedding, top_k=3)
        existing_by_embedding = [s for s in similar if s["distance"] < STRONG_MATCH_THRESHOLD]

    # Decision: which existing memory to update?
    target = None

    # Priority 1: Single-valued metadata match (most precise)
    if single_valued and existing_by_metadata:
        target = existing_by_metadata[0]
        logger.info("Dedup: metadata match id=%d", target["id"])

    # Priority 2: High-score retrieval match (score > 0.65 = very strong semantic match)
    # Threshold raised from 0.4 to 0.65 — lower value caused unrelated memories to be overwritten
    if not target and top_retrieval and top_retrieval.get("score", 0) > 0.65:
        target = top_retrieval
        logger.info("Dedup: retrieval match id=%d score=%.3f", target["id"], target["score"])

    # Priority 3: Very close embedding match
    if not target and existing_by_embedding:
        target = existing_by_embedding[0]
        logger.info("Dedup: embedding match id=%d dist=%.3f", target["id"], target["distance"])

    if target:
        old_content = target["content"]
        update_node_content(target["id"], fact, embedding)
        logger.info(
            "Command /remember updated id=%d: %r -> %r",
            target["id"], old_content[:80], fact[:80],
        )
        return {
            "action": "updated",
            "reply": f"Updated existing memory: \"{old_content[:100]}\" -> \"{fact}\"",
            "old_content": old_content,
            "new_content": fact,
            "episode_id": target["id"],
        }

    # Step 3: No match — create new episode at LLM-determined tree location
    domain_emb = await get_embedding(domain.replace("_", " "))
    category_emb = await get_embedding(category.replace("_", " "))
    trace_emb = await get_embedding(trace.replace("_", " "))

    episode_id = insert_episode(
        domain_label=domain,
        category_label=category,
        trace_label=trace,
        content=fact,
        embedding=embedding,
        importance=0.8,
        domain_embedding=domain_emb,
        category_embedding=category_emb,
        trace_embedding=trace_emb,
        entity=entity,
        attribute=attribute,
        value_text=placement["value"],
        value_type=placement["value_type"],
        single_valued=single_valued,
    )
    await refresh_ancestor_chain(episode_id)
    logger.info(
        "Command /remember created id=%d in %s > %s > %s: %r",
        episode_id, domain, category, trace, fact[:80],
    )
    return {
        "action": "created",
        "reply": f"Remembered: \"{fact}\" (stored in {domain} > {category} > {trace})",
        "content": fact,
        "episode_id": episode_id,
    }


async def handle_update(fact: str) -> dict:
    """Update an existing memory. Error if no matching memory found."""
    if len(fact.split()) < 2:
        return {"action": "error", "reply": "Please provide the updated fact."}

    # Use trace retrieval to find matching memories (handles typos via fallbacks)
    matches = await _find_similar_episodes(fact)

    if not matches:
        return {
            "action": "not_found",
            "reply": f"No existing memory found matching \"{fact}\". Use /remember to create a new one.",
        }

    best = matches[0]
    old_content = best["content"]
    embedding = await get_embedding(fact)
    update_node_content(best["id"], fact, embedding)
    logger.info(
        "Command /update updated id=%d: %r -> %r",
        best["id"], old_content[:80], fact[:80],
    )
    return {
        "action": "updated",
        "reply": f"Updated: \"{old_content[:100]}\" -> \"{fact}\"",
        "old_content": old_content,
        "new_content": fact,
        "episode_id": best["id"],
    }


async def handle_delete(query: str) -> dict:
    """Delete the closest matching memory."""
    if len(query.split()) < 1:
        return {"action": "error", "reply": "Please provide a query to find the memory to delete."}

    matches = await _find_similar_episodes(query)

    if not matches:
        return {
            "action": "not_found",
            "reply": f"No memory found matching \"{query}\".",
        }

    target = matches[0]
    content = target["content"]
    remove_memory(target["id"])
    logger.info("Command /delete removed id=%d: %r", target["id"], content[:80])
    return {
        "action": "deleted",
        "reply": f"Deleted memory: \"{content}\"",
        "deleted_content": content,
        "episode_id": target["id"],
    }


async def handle_recall(query: str) -> dict:
    """Search memories and return formatted results."""
    if get_memory_count() == 0:
        return {"action": "empty", "reply": "No memories stored yet.", "results": []}

    trace_result = await trace_retrieval(query)
    results = trace_result.get("final_results", [])

    if not results:
        return {
            "action": "no_results",
            "reply": f"No memories found for \"{query}\".",
            "results": [],
        }

    formatted = [f"- {r['content']} (score: {r['score']:.2f})" for r in results[:5]]
    reply = f"Found {len(results)} memories for \"{query}\":\n" + "\n".join(formatted)
    return {
        "action": "found",
        "reply": reply,
        "results": results,
    }


COMMAND_HANDLERS = {
    "remember": handle_remember,
    "update": handle_update,
    "delete": handle_delete,
    "recall": handle_recall,
}


async def execute_command(command: str, argument: str) -> dict:
    """Execute a parsed command and return the result."""
    handler = COMMAND_HANDLERS.get(command)
    if not handler:
        return {"action": "error", "reply": f"Unknown command: /{command}"}
    return await handler(argument)
