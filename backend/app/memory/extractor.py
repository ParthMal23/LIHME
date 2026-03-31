import json
import logging
import re

import httpx
from json_repair import repair_json

from app.memory.canonical import (
    FAMILY_ENTITIES,
    canonicalize_attribute,
    canonicalize_entity,
    canonicalize_value,
    canonicalize_value_type,
    infer_metadata_from_memory,
    is_single_valued_attribute,
    normalize_label,
)
from app.core.config import CHAT_MODEL, OLLAMA_BASE_URL
from app.core.embeddings import get_embedding
from app.memory.database import (
    find_episode_by_metadata,
    find_node,
    find_trace_by_episode_metadata,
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

ATTRIBUTE_HINTS = {
    "name": (" name ", " named ", "'s name", "called "),
    "age": (" years old", " age "),
    "profession": (" works as ", " is a ", " profession ", " job "),
    "company": (" works at ", " company "),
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
- "fact": A complete, self-contained sentence. NEVER save bare values.
- "importance": Float 0.0-1.0.
- "old_fact": Optional previous fact being replaced.
- "domain": One of: "identity", "health", "education", "work", "preferences", "relationships", "lifestyle", "other"
- "category": Short grouping label.
- "trace": Short topic/entity label.
- "entity": Optional stable object/person/institution/project the fact is about.
- "attribute": Optional specific property of the entity/topic.
- "value": Optional normalized value for the fact.
- "value_type": Optional type of the value. Examples: "person_name", "profession", "number", "organization", "summary"
- "single_valued": true if this attribute normally has only one current value per entity.
- "path_candidates": Optional list of 1-3 candidate paths from broad to specific.

Rules:
- Extract ALL personal facts, not just the most recent message.
- Prefer stable reusable structure and canonical values.
- Use entity/attribute/value semantics, not only taxonomy labels.
- If there is nothing personal to extract, return: [{"operation": "NOOP"}]
- Output ONLY the JSON array.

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
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def _parse_json_regex(text: str) -> list[dict] | None:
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
    prompt = EXTRACTION_PROMPT + conversation_text

    raw = await _call_ollama(prompt)
    logger.info("Extractor raw output: %s", raw[:300])

    parsed = _parse_json_strict(raw)
    if parsed is not None:
        return parsed

    # json-repair replaces _parse_json_regex — handles truncated brackets, missing quotes, etc.
    result = repair_json(raw, return_objects=True)
    if isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict):
        return result

    simple_prompt = (
        "Extract personal facts from this conversation as a JSON array. "
        "Each object needs: operation, fact, importance, domain, category, trace, "
        "optional entity, optional attribute, optional value, optional value_type, "
        "optional single_valued, optional path_candidates. Output ONLY valid JSON.\n\n"
        + conversation_text
    )
    raw2 = await _call_ollama(simple_prompt)
    logger.info("Extractor retry output: %s", raw2[:300])

    parsed = _parse_json_strict(raw2)
    if parsed is not None:
        return parsed

    result2 = repair_json(raw2, return_objects=True)
    if isinstance(result2, list) and len(result2) > 0 and isinstance(result2[0], dict):
        return result2

    logger.warning("All extraction layers failed. Falling back to NOOP.")
    return [{"operation": "NOOP"}]


def _augment_with_summary_memory(conversation_text: str, facts: list[dict]) -> list[dict]:
    """Add one canonical summary fact for long entity-centric user updates."""
    lines = [line.strip() for line in conversation_text.splitlines() if line.strip()]
    user_lines = [line[6:].strip() for line in lines if line.startswith("User: ")]
    if len(user_lines) != 1:
        return facts

    user_text = user_lines[0]
    if len(user_text.split()) < 12:
        return facts

    inferred = infer_metadata_from_memory(user_text)
    if not inferred["entity"]:
        return facts

    if not any(keyword in user_text.lower() for keyword in ("project", "summary")) and "." not in user_text:
        return facts

    if any(
        canonicalize_entity(str(fact.get("entity", ""))) == inferred["entity"]
        and canonicalize_attribute(str(fact.get("attribute", ""))) == "summary"
        for fact in facts
    ):
        return facts

    base = next((fact for fact in facts if fact.get("operation", "ADD").upper() != "NOOP"), {})
    return [
        *facts,
        {
            "operation": "ADD",
            "fact": user_text,
            "importance": max(float(base.get("importance", 0.7)), 0.7),
            "domain": base.get("domain", "other"),
            "category": base.get("category", "summary"),
            "trace": base.get("trace", inferred["entity"] or "summary"),
            "entity": inferred["entity"],
            "attribute": "summary",
            "value": inferred["value_text"],
            "value_type": "summary",
            "single_valued": True,
            "path_candidates": base.get("path_candidates", []),
        },
    ]


def _normalize_path_candidates(raw_paths) -> list[list[str]]:
    if not isinstance(raw_paths, list):
        return []
    normalized = []
    for path in raw_paths:
        if isinstance(path, str):
            parts = re.split(r"[/>]", path)
            labels = [normalize_label(part) for part in parts if str(part).strip()]
            if labels:
                normalized.append(labels)
            continue
        if not isinstance(path, list):
            continue
        labels = [normalize_label(str(part)) for part in path if str(part).strip()]
        if labels:
            normalized.append(labels)
    return normalized[:3]


def _candidate_labels(*groups) -> list[str]:
    seen = set()
    labels = []
    for group in groups:
        if not group:
            continue
        values = group if isinstance(group, list) else [group]
        for value in values:
            if not value:
                continue
            label = normalize_label(str(value))
            if label and label not in seen:
                seen.add(label)
                labels.append(label)
    return labels


def _path_segments(paths: list[list[str]], index: int) -> list[str]:
    return [path[index] for path in paths if len(path) > index]


def _lexical_similarity(a: str, b: str) -> float:
    a_tokens = set(a.split("_"))
    b_tokens = set(b.split("_"))
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / max(len(a_tokens), len(b_tokens))


def _resolve_best_existing_child(children: list[dict], candidates: list[str]) -> dict | None:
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


def _extract_canonical_fact(entry: dict, fact_text: str) -> dict:
    entity = canonicalize_entity(str(entry.get("entity", ""))) if entry.get("entity") else ""
    attribute = canonicalize_attribute(str(entry.get("attribute", ""))) if entry.get("attribute") else ""
    value = canonicalize_value(str(entry.get("value", ""))) if entry.get("value") else ""
    value_type = canonicalize_value_type(str(entry.get("value_type", ""))) if entry.get("value_type") else ""
    inferred = infer_metadata_from_memory(
        content=fact_text,
        trace_label=str(entry.get("trace", "")),
        category_label=str(entry.get("category", "")),
        domain_label=str(entry.get("domain", "")),
    )
    resolved_attribute = attribute or inferred["attribute"]
    single_valued = bool(entry.get("single_valued", False)) or is_single_valued_attribute(resolved_attribute)
    return {
        "entity": entity or inferred["entity"],
        "attribute": resolved_attribute,
        "value": value or inferred["value_text"],
        "value_type": value_type or inferred["value_type"],
        "single_valued": single_valued,
    }


def _resolve_labels(entry: dict, canonical_fact: dict) -> tuple[str, str, str]:
    path_candidates = _normalize_path_candidates(entry.get("path_candidates"))

    domain_options = _candidate_labels(entry.get("domain", "other"), _path_segments(path_candidates, 0))
    existing_domains = {node["label"] for node in get_domains()}
    domain = next((option for option in domain_options if option in existing_domains), None)
    if not domain:
        domain = domain_options[0] if domain_options else "other"

    entity_label = canonical_fact["entity"]
    attribute_label = canonical_fact["attribute"]
    if entity_label in FAMILY_ENTITIES:
        domain = "relationships"

    domain_node = find_node("domain", domain)
    domain_children = get_children(domain_node["id"], "category") if domain_node else []
    category_candidates = _candidate_labels(entry.get("category"), _path_segments(path_candidates, 1), attribute_label)
    if not category_candidates:
        category_candidates = ["general"]
    matched_category = _resolve_best_existing_child(domain_children, category_candidates)
    category = matched_category["label"] if matched_category else category_candidates[0]
    if entity_label in FAMILY_ENTITIES:
        category = "family"

    metadata_trace = find_trace_by_episode_metadata(domain, entity_label, attribute_label) if entity_label and attribute_label else None
    if metadata_trace:
        category_node = find_node("category", category, parent_id=domain_node["id"]) if domain_node else None
        if category_node:
            return domain, category_node["label"], metadata_trace["label"]

    category_node = find_node("category", category, parent_id=domain_node["id"]) if domain_node else None
    trace_children = get_children(category_node["id"], "trace") if category_node else []
    trace_candidates = _candidate_labels(
        entry.get("trace"),
        _path_segments(path_candidates, 2),
        _path_segments(path_candidates, 3),
        attribute_label,
    )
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
    trace_node = _find_resolved_trace(domain, category, trace)
    if trace_node:
        results = search_within_subtree(trace_node["id"], embedding, top_k=top_k)
        if results:
            return results
    return search_all_episodes(embedding, top_k=top_k)


def _attribute_matches_episode(content: str, attribute: str) -> bool:
    if not attribute:
        return False
    normalized = f" {normalize_label(content).replace('_', ' ')} "
    direct = attribute.replace("_", " ")
    if f" {direct} " in normalized:
        return True
    for hint in ATTRIBUTE_HINTS.get(attribute, ()):
        if hint in normalized:
            return True
    return False


def _find_attribute_matches(trace_node: dict | None, attribute: str) -> list[dict]:
    if not trace_node or not attribute:
        return []
    episodes = get_children(trace_node["id"], "episode")
    return [episode for episode in episodes if _attribute_matches_episode(episode["content"], attribute)]


async def extract_and_store(conversation_text: str) -> dict:
    facts = _augment_with_summary_memory(conversation_text, await _parse_with_retry(conversation_text))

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

        canonical_fact = _extract_canonical_fact(entry, fact_text)
        domain, category, trace = _resolve_labels(entry, canonical_fact)
        entity = canonical_fact["entity"]
        attribute = canonical_fact["attribute"]
        value_text = canonical_fact["value"]
        value_type = canonical_fact["value_type"]
        single_valued = canonical_fact["single_valued"]

        embedding = await get_embedding(fact_text)
        domain_emb = await get_embedding(domain.replace("_", " "))
        category_emb = await get_embedding(category.replace("_", " "))
        trace_emb = await get_embedding(trace.replace("_", " "))

        trace_node = _find_resolved_trace(domain, category, trace)
        attribute_matches = _find_attribute_matches(trace_node, attribute)
        metadata_matches = find_episode_by_metadata(domain, entity, attribute) if entity and attribute else []

        if op == "UPDATE":
            candidates_to_remove = {}
            for episode in [*metadata_matches, *attribute_matches]:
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
                entity=entity,
                attribute=attribute,
                value_text=value_text,
                value_type=value_type,
                single_valued=single_valued,
            )
            await refresh_ancestor_chain(episode_id)
            updated += 1
            continue

        if get_memory_count() > 0:
            if metadata_matches and value_text and any(mem["value_text"] == value_text for mem in metadata_matches):
                logger.info(
                    "Skipping metadata duplicate for domain=%s entity=%s attribute=%s value=%s",
                    domain,
                    entity,
                    attribute,
                    value_text,
                )
                skipped += 1
                continue

            if single_valued and (attribute_matches or metadata_matches):
                logger.info(
                    "Replacing single-valued metadata memories for domain=%s entity=%s attribute=%s",
                    domain,
                    entity,
                    attribute,
                )
                for episode in {episode["id"]: episode for episode in [*metadata_matches, *attribute_matches]}.values():
                    remove_memory(episode["id"])
            else:
                existing = _search_existing_for_entry(embedding, domain, category, trace, top_k=2)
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
            entity=entity,
            attribute=attribute,
            value_text=value_text,
            value_type=value_type,
            single_valued=single_valued,
        )
        await refresh_ancestor_chain(episode_id)
        added += 1

    result = {"added": added, "updated": updated, "skipped": skipped}
    logger.info("Extraction complete: %s", result)
    return result
