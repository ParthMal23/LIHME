import json
import logging
import re

import httpx

from app.core.config import CHAT_MODEL, OLLAMA_BASE_URL
from app.core.embeddings import get_embedding
from app.memory.database import (
    find_node,
    get_children,
    get_domains,
    get_memory_count,
    insert_episode,
    refresh_ancestor_chain,
    remove_memory,
    search_all_episodes,
    search_within_subtree,
)

logger = logging.getLogger(__name__)

FAMILY_ENTITIES = {
    "mother",
    "mom",
    "father",
    "dad",
    "sister",
    "brother",
    "wife",
    "husband",
    "son",
    "daughter",
    "pet",
}

ENTITY_ALIASES = {
    "mom": "mother",
    "mother": "mother",
    "dad": "father",
    "father": "father",
    "sis": "sister",
    "bro": "brother",
}

ATTRIBUTE_ALIASES = {
    "job": "profession",
    "job_title": "profession",
    "work": "profession",
    "company_name": "company",
    "college": "university",
    "full_name": "name",
}

SINGLE_VALUED_ATTRIBUTES = {
    "name",
    "age",
    "profession",
    "company",
    "university",
    "school",
    "cgpa",
    "gpa",
    "birthday",
    "birth_date",
    "birth_year",
    "current_job",
}

ATTRIBUTE_HINTS = {
    "name": (" name ", " named ", "'s name", "called "),
    "age": (" years old", " age ",),
    "profession": (" works as ", " is a ", " profession ", " job "),
    "company": (" works at ", " company ", " at "),
    "university": (" university ", " studies at ", " study at "),
    "school": (" school ",),
    "cgpa": (" cgpa ", " gpa ", " out of "),
    "gpa": (" gpa ", " cgpa "),
    "birthday": (" birthday ", " born on "),
    "birth_date": (" birthday ", " born on "),
    "birth_year": (" born in ",),
}

EXTRACTION_PROMPT = """You are a background memory manager. Analyze the conversation below and extract personal facts about the user that should be remembered across sessions.

For each fact, output a JSON array of objects with these fields:
- "operation": "ADD" (new fact) or "UPDATE" (corrects/replaces a previous fact) or "NOOP" (nothing worth saving)
- "fact": A complete, self-contained sentence. NEVER save bare values. Always include context like "The user's name is Aarav" or "The user's favorite color is blue".
- "importance": Float 0.0-1.0. Name/medical/allergies = 1.0, job/education/location = 0.8, preferences/hobbies = 0.5, casual/trivial = 0.2.
- "old_fact": (Only for UPDATE) The previous fact being replaced.
- "domain": One of: "identity", "health", "education", "work", "preferences", "relationships", "lifestyle", "other"
- "category": A short subcategory label within the domain. Examples: "name", "allergy", "university", "job_title", "food", "sports", "pet", "hobby", "family"
- "trace": A specific topic thread. Examples: "sports_preference", "food_preference", "current_job", "pet_info"
- "entity": Optional stable object/person/institution/project the fact is about. Examples: "northbridge_university", "mother", "infosys", "bruno"
- "attribute": Optional specific property of the entity or topic. Examples: "cgpa", "profession", "tech_stack", "birth_date"
- "path_candidates": Optional list of 1-3 candidate paths from broad to specific. Each path is a list of short labels.

Rules:
- Extract ALL personal facts, not just the most recent message.
- If the user corrects a previous fact (e.g., "actually my name is X"), that is an UPDATE.
- Prefer stable reusable structure. Reuse canonical domains and avoid inventing synonyms when a common label already fits.
- Keep candidate paths short but meaningful. Example: ["education", "university", "northbridge_university", "academics", "cgpa"]
- If there is nothing personal to extract, return: [{"operation": "NOOP"}]
- Output ONLY the JSON array. No markdown, no explanation.

Example output:
[{"operation": "ADD", "fact": "The user's name is Aarav Mehta", "importance": 1.0, "domain": "identity", "category": "name", "trace": "full_name", "entity": "user", "attribute": "full_name", "path_candidates": [["identity", "personal", "full_name"]]}, {"operation": "ADD", "fact": "The user is allergic to peanuts", "importance": 1.0, "domain": "health", "category": "allergy", "trace": "food_allergy", "entity": "peanuts", "attribute": "allergy", "path_candidates": [["health", "allergy", "peanuts"]]}]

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
            timeout=300.0,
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
    match = re.search(r"\[[\s\S]*\]", text)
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

    simple_prompt = (
        "Extract personal facts from this conversation as a JSON array. "
        "Each object needs: operation (ADD/UPDATE/NOOP), fact (full sentence), "
        "importance (0-1), domain, category, trace, optional entity, optional attribute, "
        "optional path_candidates. Output ONLY valid JSON.\n\n" + conversation_text
    )
    raw2 = await _call_ollama(simple_prompt)
    logger.info("Extractor retry output: %s", raw2[:300])

    parsed = _parse_json_strict(raw2)
    if parsed is not None:
        return parsed

    parsed = _parse_json_regex(raw2)
    if parsed is not None:
        return parsed

    logger.warning("All extraction layers failed. Falling back to NOOP.")
    return [{"operation": "NOOP"}]


def _normalize_label(label: str) -> str:
    """Normalize a label to lowercase with underscores."""
    return label.strip().lower().replace(" ", "_").replace("-", "_")


def _canonicalize_entity(label: str) -> str:
    """Map entity aliases into stable canonical labels."""
    normalized = _normalize_label(label)
    normalized = re.sub(r"^(the_)?user'?s_", "", normalized)
    normalized = re.sub(r"_name$", "", normalized)
    normalized = normalized.replace("father's", "father").replace("mother's", "mother")
    return ENTITY_ALIASES.get(normalized, normalized)


def _canonicalize_attribute(label: str) -> str:
    """Map attribute aliases into stable canonical labels."""
    normalized = _normalize_label(label)
    return ATTRIBUTE_ALIASES.get(normalized, normalized)


def _normalize_path_candidates(raw_paths) -> list[list[str]]:
    """Normalize path candidate labels into canonical token lists."""
    if not isinstance(raw_paths, list):
        return []

    normalized = []
    for path in raw_paths:
        if not isinstance(path, list):
            continue
        labels = [_normalize_label(str(part)) for part in path if str(part).strip()]
        if labels:
            normalized.append(labels)
    return normalized[:3]


def _candidate_labels(*groups) -> list[str]:
    """Flatten candidate label groups while preserving order and uniqueness."""
    seen = set()
    labels = []
    for group in groups:
        if not group:
            continue
        values = group if isinstance(group, list) else [group]
        for value in values:
            if not value:
                continue
            label = _normalize_label(str(value))
            if label and label not in seen:
                seen.add(label)
                labels.append(label)
    return labels


def _path_segments(paths: list[list[str]], index: int) -> list[str]:
    """Extract candidate labels at a specific path depth."""
    return [path[index] for path in paths if len(path) > index]


def _lexical_similarity(a: str, b: str) -> float:
    """Simple lexical similarity for path reuse without extra model calls."""
    a_tokens = set(a.split("_"))
    b_tokens = set(b.split("_"))
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / max(len(a_tokens), len(b_tokens))


def _resolve_best_existing_child(children: list[dict], candidates: list[str]) -> dict | None:
    """Reuse an existing child node if one of the candidates matches closely."""
    if not children or not candidates:
        return None

    child_map = {child["label"]: child for child in children}
    for candidate in candidates:
        if candidate in child_map:
            return child_map[candidate]

    best_child = None
    best_score = 0.0
    for candidate in candidates:
        for child in children:
            score = _lexical_similarity(candidate, child["label"])
            if score > best_score:
                best_score = score
                best_child = child

    return best_child if best_score >= 0.6 else None


def _resolve_labels(entry: dict) -> tuple[str, str, str]:
    """Resolve structured insertion hints into the current 3-level hierarchy."""
    path_candidates = _normalize_path_candidates(entry.get("path_candidates"))

    domain_options = _candidate_labels(entry.get("domain", "other"), _path_segments(path_candidates, 0))
    existing_domains = {node["label"] for node in get_domains()}
    domain = next((option for option in domain_options if option in existing_domains), None)
    if not domain:
        domain = domain_options[0] if domain_options else "other"

    entity_label = _canonicalize_entity(str(entry.get("entity", ""))) if entry.get("entity") else ""
    attribute_label = _canonicalize_attribute(str(entry.get("attribute", ""))) if entry.get("attribute") else ""

    if entity_label in FAMILY_ENTITIES:
        domain = "relationships"

    domain_node = find_node("domain", domain)
    domain_children = get_children(domain_node["id"], "category") if domain_node else []
    category_candidates = _candidate_labels(
        entry.get("category"),
        _path_segments(path_candidates, 1),
        entry.get("attribute"),
    )
    if not category_candidates:
        category_candidates = ["general"]
    matched_category = _resolve_best_existing_child(domain_children, category_candidates)
    category = matched_category["label"] if matched_category else category_candidates[0]

    if entity_label in FAMILY_ENTITIES:
        category = "family"

    category_node = find_node("category", category, parent_id=domain_node["id"]) if domain_node else None
    trace_children = get_children(category_node["id"], "trace") if category_node else []
    path_entity = _candidate_labels(_path_segments(path_candidates, 2), _path_segments(path_candidates, 3))
    trace_candidates = _candidate_labels(entry.get("trace"), path_entity, attribute_label)
    if not trace_candidates:
        flat_segments = [segment for path in path_candidates for segment in path[1:]]
        trace_candidates = _candidate_labels(flat_segments[-2:] if flat_segments else [])
    if not trace_candidates:
        trace_candidates = ["misc"]

    if entity_label:
        trace_candidates = _candidate_labels(entity_label, trace_candidates)

    matched_trace = _resolve_best_existing_child(trace_children, trace_candidates)
    trace = matched_trace["label"] if matched_trace else trace_candidates[0]

    return domain, category, trace


def _find_resolved_trace(domain: str, category: str, trace: str) -> dict | None:
    """Get the resolved trace node if it exists."""
    domain_node = find_node("domain", domain)
    if not domain_node:
        return None
    category_node = find_node("category", category, parent_id=domain_node["id"])
    if not category_node:
        return None
    return find_node("trace", trace, parent_id=category_node["id"])


def _search_existing_for_entry(
    embedding: list[float],
    domain: str,
    category: str,
    trace: str,
    top_k: int = 3,
) -> list[dict]:
    """Search likely matching memories inside the resolved subtree first."""
    trace_node = _find_resolved_trace(domain, category, trace)
    if trace_node:
        results = search_within_subtree(trace_node["id"], embedding, top_k=top_k)
        if results:
            return results
    return search_all_episodes(embedding, top_k=top_k)


def _attribute_matches_episode(content: str, attribute: str) -> bool:
    """Detect whether an episode likely stores a given attribute."""
    if not attribute:
        return False

    normalized = f" {_normalize_label(content).replace('_', ' ')} "
    direct = attribute.replace("_", " ")
    if f" {direct} " in normalized:
        return True

    for hint in ATTRIBUTE_HINTS.get(attribute, ()):
        if hint in normalized:
            return True
    return False


def _find_attribute_matches(trace_node: dict | None, attribute: str) -> list[dict]:
    """Find likely single-valued attribute memories under the resolved trace."""
    if not trace_node or not attribute:
        return []

    episodes = get_children(trace_node["id"], "episode")
    return [episode for episode in episodes if _attribute_matches_episode(episode["content"], attribute)]


async def extract_and_store(conversation_text: str) -> dict:
    """Extract facts from conversation and persist to H-MEM tree."""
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

        domain, category, trace = _resolve_labels(entry)
        attribute = _canonicalize_attribute(str(entry.get("attribute", ""))) if entry.get("attribute") else ""
        embedding = await get_embedding(fact_text)

        domain_emb = await get_embedding(domain.replace("_", " "))
        category_emb = await get_embedding(category.replace("_", " "))
        trace_emb = await get_embedding(trace.replace("_", " "))
        trace_node = _find_resolved_trace(domain, category, trace)
        attribute_matches = _find_attribute_matches(trace_node, attribute)

        if op == "UPDATE":
            candidates_to_remove = {}
            for episode in attribute_matches:
                candidates_to_remove[episode["id"]] = episode
            for search_text in [entry.get("old_fact", ""), fact_text]:
                if not search_text:
                    continue
                search_emb = await get_embedding(search_text)
                existing = _search_existing_for_entry(search_emb, domain, category, trace, top_k=3)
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
            if get_memory_count() > 0:
                existing = _search_existing_for_entry(embedding, domain, category, trace, top_k=2)
                if existing and existing[0]["distance"] < 0.5:
                    logger.info("Skipping near-duplicate: %s", fact_text)
                    skipped += 1
                    continue

                if attribute in SINGLE_VALUED_ATTRIBUTES and attribute_matches:
                    logger.info(
                        "Replacing single-valued attribute memories for trace=%s attribute=%s",
                        trace,
                        attribute,
                    )
                    for episode in attribute_matches:
                        remove_memory(episode["id"])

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
