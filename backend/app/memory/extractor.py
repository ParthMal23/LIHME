import json
import re
import logging
import httpx
from app.core.config import OLLAMA_BASE_URL, CHAT_MODEL
from app.core.embeddings import get_embedding
from app.memory.database import (
    insert_episode,
    search_all_episodes,
    remove_memory,
    get_memory_count,
    refresh_ancestor_chain,
)

logger = logging.getLogger(__name__)

EXTRACTION_PROMPT = """You are a background memory manager. Analyze the conversation below and extract personal facts about the user that should be remembered across sessions.

For each fact, output a JSON array of objects with these fields:
- "operation": "ADD" (new fact) or "UPDATE" (corrects/replaces a previous fact) or "NOOP" (nothing worth saving)
- "fact": A complete, self-contained sentence. NEVER save bare values. Always include context like "The user's name is Aarav" or "The user's favorite color is blue".
- "importance": Float 0.0-1.0. Name/medical/allergies = 1.0, job/education/location = 0.8, preferences/hobbies = 0.5, casual/trivial = 0.2.
- "old_fact": (Only for UPDATE) The previous fact being replaced.
- "domain": One of: "identity", "health", "education", "work", "preferences", "relationships", "lifestyle", "other"
- "category": A short subcategory label within the domain. Examples: "name", "allergy", "university", "job_title", "food", "sports", "pet", "hobby", "family"
- "trace": A specific topic thread. Examples: "sports_preference", "food_preference", "current_job", "pet_info"

Rules:
- Extract ALL personal facts, not just the most recent message.
- If the user corrects a previous fact (e.g., "actually my name is X"), that is an UPDATE.
- If there is nothing personal to extract, return: [{"operation": "NOOP"}]
- Output ONLY the JSON array. No markdown, no explanation.

Example output:
[{"operation": "ADD", "fact": "The user's name is Aarav Mehta", "importance": 1.0, "domain": "identity", "category": "name", "trace": "full_name"}, {"operation": "ADD", "fact": "The user is allergic to peanuts", "importance": 1.0, "domain": "health", "category": "allergy", "trace": "food_allergy"}]

Conversation:
"""


async def _call_ollama(prompt: str) -> str:
    """Call Ollama generation and return raw text."""
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": CHAT_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=180.0,
        )
        response.raise_for_status()
        return response.json()["response"]


def _parse_json_strict(text: str) -> list[dict] | None:
    """Layer 1: Direct json.loads()."""
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def _parse_json_regex(text: str) -> list[dict] | None:
    """Layer 2: Extract JSON array via regex."""
    match = re.search(r'\[[\s\S]*\]', text)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
        except (json.JSONDecodeError, TypeError):
            pass
    return None


async def _parse_with_retry(conversation_text: str) -> list[dict]:
    """4-layer fallback: strict -> regex -> simplified retry -> NOOP."""
    prompt = EXTRACTION_PROMPT + conversation_text

    raw = await _call_ollama(prompt)
    logger.info("Extractor raw output: %s", raw[:300])

    parsed = _parse_json_strict(raw)
    if parsed is not None:
        return parsed

    parsed = _parse_json_regex(raw)
    if parsed is not None:
        return parsed

    # Layer 3: Simplified retry
    simple_prompt = (
        "Extract personal facts from this conversation as a JSON array. "
        "Each object needs: operation (ADD/UPDATE/NOOP), fact (full sentence), "
        "importance (0-1), domain, category, trace. "
        "Output ONLY valid JSON.\n\n" + conversation_text
    )
    raw2 = await _call_ollama(simple_prompt)
    logger.info("Extractor retry output: %s", raw2[:300])

    parsed = _parse_json_strict(raw2)
    if parsed is not None:
        return parsed

    parsed = _parse_json_regex(raw2)
    if parsed is not None:
        return parsed

    # Layer 4: NOOP fallback
    logger.warning("All extraction layers failed. Falling back to NOOP.")
    return [{"operation": "NOOP"}]


def _normalize_label(label: str) -> str:
    """Normalize a label to lowercase with underscores."""
    return label.strip().lower().replace(" ", "_").replace("-", "_")


async def extract_and_store(conversation_text: str) -> dict:
    """Extract facts from conversation and persist to H-MEM tree.

    Returns a summary of operations performed.
    """
    facts = await _parse_with_retry(conversation_text)

    added = 0
    updated = 0
    skipped = 0

    for entry in facts:
        op = entry.get("operation", "NOOP").upper()
        fact_text = entry.get("fact", "")
        importance = float(entry.get("importance", 0.5))

        if op == "NOOP" or not fact_text:
            skipped += 1
            continue

        # Extract hierarchy labels with fallbacks
        domain = _normalize_label(entry.get("domain", "other"))
        category = _normalize_label(entry.get("category", "general"))
        trace = _normalize_label(entry.get("trace", "misc"))

        embedding = await get_embedding(fact_text)

        # Generate proper label embeddings for hierarchy nodes
        # so domain/category/trace routing works accurately
        domain_emb = await get_embedding(domain.replace("_", " "))
        category_emb = await get_embedding(category.replace("_", " "))
        trace_emb = await get_embedding(trace.replace("_", " "))

        if op == "UPDATE":
            # Find and remove old versions using both old_fact AND new fact
            candidates_to_remove = {}
            for search_text in [entry.get("old_fact", ""), fact_text]:
                if not search_text:
                    continue
                search_emb = await get_embedding(search_text)
                existing = search_all_episodes(search_emb, top_k=3)
                for mem in existing:
                    if mem["distance"] < 0.6:
                        candidates_to_remove[mem["id"]] = mem
            for mem in candidates_to_remove.values():
                logger.info("Removing outdated memory id=%d: %s", mem["id"], mem["content"])
                remove_memory(mem["id"])

            episode_id = insert_episode(
                domain_label=domain,
                category_label=category,
                trace_label=trace,
                content=fact_text,
                embedding=embedding,
                importance=importance,
                domain_embedding=domain_emb,
                category_embedding=category_emb,
                trace_embedding=trace_emb,
            )
            await refresh_ancestor_chain(episode_id)
            updated += 1

        elif op == "ADD":
            # Check for near-duplicates before adding
            if get_memory_count() > 0:
                existing = search_all_episodes(embedding, top_k=1)
                if existing and existing[0]["distance"] < 0.5:
                    logger.info("Skipping near-duplicate: %s", fact_text)
                    skipped += 1
                    continue

            episode_id = insert_episode(
                domain_label=domain,
                category_label=category,
                trace_label=trace,
                content=fact_text,
                embedding=embedding,
                importance=importance,
                domain_embedding=domain_emb,
                category_embedding=category_emb,
                trace_embedding=trace_emb,
            )
            await refresh_ancestor_chain(episode_id)
            added += 1

    result = {"added": added, "updated": updated, "skipped": skipped}
    logger.info("Extraction complete: %s", result)
    return result
