import re
from datetime import date, datetime

FAMILY_ENTITIES = {
    "mother",
    "father",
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
    "occupation": "profession",
    "current_occupation": "profession",
    "current_profession": "profession",
    "current_role": "profession",
    "role": "profession",
    "company_name": "company",
    "college": "university",
    "full_name": "name",
    "tech_stack": "technology_stack",
    "stack": "technology_stack",
    "project_overview": "summary",
    "overview": "summary",
    "details": "summary",
}

VALUE_TYPE_ALIASES = {
    "person": "person_name",
    "name": "person_name",
    "org": "organization",
    "company": "organization",
}

SINGLE_VALUED_ATTRIBUTES = {
    "name",
    "nickname",
    "age",
    "city",
    "hometown",
    "degree",
    "year",
    "diet",
    "profession",
    "company",
    "university",
    "school",
    "cgpa",
    "gpa",
    "birthday",
    "birth_date",
    "birth_year",
    "origin_city",
    "mother_tongue",
    "academic_year",
    "current_job",
    "summary",
    "spoken_languages",
    "sleep_schedule",
    "morning_routine",
    "vehicle",
    "eyesight",
    "gaming_setup",
    "dream_destination",
    "career_goal",
    "favorite_food",
    "favorite_drink",
    "favorite_movie",
    "favorite_artist",
    "favorite_sport",
    "favorite_restaurant",
}


def is_single_valued_attribute(attribute: str) -> bool:
    if not attribute:
        return False
    return attribute in SINGLE_VALUED_ATTRIBUTES or attribute.startswith("favorite_")


def normalize_label(label: str) -> str:
    normalized = label.strip().lower()
    normalized = normalized.replace("/", "_").replace(" ", "_").replace("-", "_")
    normalized = re.sub(r"[^a-z0-9_]+", "", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized


def canonicalize_entity(label: str) -> str:
    normalized = normalize_label(label)
    normalized = re.sub(r"^(the_)?users_", "", normalized)
    normalized = re.sub(r"^(the_)?user_", "", normalized)
    normalized = re.sub(r"_name$", "", normalized)
    normalized = re.sub(r"_(details|info|information|profile)$", "", normalized)
    return ENTITY_ALIASES.get(normalized, normalized)


def canonicalize_attribute(label: str) -> str:
    normalized = normalize_label(label)
    return ATTRIBUTE_ALIASES.get(normalized, normalized)


def canonicalize_value(label: str) -> str:
    if not label:
        return ""
    cleaned = re.sub(r"^(a|an|the)\s+", "", label.strip(), flags=re.IGNORECASE)
    numeric_match = re.fullmatch(r"[+-]?\d+(?:\.\d+)?", cleaned)
    if numeric_match:
        return cleaned
    return normalize_label(cleaned)


_DATE_FORMATS = ("%d %B %Y", "%B %d, %Y", "%d %b %Y", "%b %d, %Y")


def _parse_date(text: str) -> str | None:
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def normalize_fact_value(value: str, value_type: str | None, attribute: str) -> str:
    """Date-aware value normaliser: ISO for dates, else canonicalize_value."""
    text = (value or "").strip()
    iso = _parse_date(text)
    vtype = value_type.strip().lower() if isinstance(value_type, str) else ""
    dated = vtype == "date" or attribute.endswith("_date")
    if iso:
        return iso
    if dated:
        return text
    return canonicalize_value(text)


def canonicalize_value_type(label: str) -> str:
    normalized = normalize_label(label)
    return VALUE_TYPE_ALIASES.get(normalized, normalized)


def infer_metadata_from_memory(content: str, trace_label: str = "", category_label: str = "", domain_label: str = "") -> dict:
    """Infer canonical metadata for an existing memory episode."""
    text = content.strip()
    lowered = text.lower()
    trace = canonicalize_entity(trace_label) if trace_label else ""
    category = normalize_label(category_label) if category_label else ""
    domain = normalize_label(domain_label) if domain_label else ""

    entity = ""
    relationship_context = domain == "relationships" or category == "family" or trace in FAMILY_ENTITIES
    for candidate in FAMILY_ENTITIES:
        if relationship_context and re.search(rf"\b{candidate}\b", lowered):
            entity = candidate
            break

    attribute = ""
    value_text = ""
    value_type = ""

    name_match = re.search(r"(?:name is|named)\s+([A-Za-z][A-Za-z\s'-]+)", text, re.IGNORECASE)
    if name_match:
        attribute = "name"
        value_text = canonicalize_value(name_match.group(1))
        value_type = "person_name"

    age_match = re.search(r"(\d{1,3})\s+years?\s+old", lowered)
    if age_match:
        attribute = attribute or "age"
        value_text = value_text or canonicalize_value(age_match.group(1))
        value_type = value_type or "number"

    cgpa_match = re.search(r"\b(?:cgpa|gpa)\s+(?:(?:is|of)\s+)?([0-9]+(?:\.[0-9]+)?)", lowered)
    if cgpa_match:
        attribute = "cgpa" if "cgpa" in lowered else "gpa"
        value_text = canonicalize_value(cgpa_match.group(1))
        value_type = "number"

    favorite_match = re.search(r"favorite\s+([A-Za-z][A-Za-z\s_-]+?)\s+is\s+([A-Za-z0-9][A-Za-z0-9\s&',-]+)", text, re.IGNORECASE)
    if favorite_match:
        thing = normalize_label(favorite_match.group(1))
        attribute = f"favorite_{thing}"
        value_text = canonicalize_value(favorite_match.group(2))
        value_type = "preference"
        entity = entity or "user"

    spoken_match = re.search(r"\b(?:speak|speaks)\s+([A-Za-z][A-Za-z\s,]*(?:and\s+[A-Za-z][A-Za-z\s]*)?)", text, re.IGNORECASE)
    if spoken_match and ("language" in lowered or "speak" in lowered):
        attribute = attribute or "spoken_languages"
        value_text = value_text or canonicalize_value(spoken_match.group(1))
        value_type = value_type or "list"
        entity = entity or "user"

    if "works as" in lowered or re.search(r"\bis a\b", lowered):
        profession_match = re.search(r"(?:works as|is a)\s+([A-Za-z][A-Za-z\s'-]+)", text, re.IGNORECASE)
        if profession_match:
            attribute = attribute or "profession"
            value_text = value_text or canonicalize_value(profession_match.group(1))
            value_type = value_type or "profession"

    if "works at" in lowered:
        company_match = re.search(r"works at\s+([A-Za-z][A-Za-z\s&'-]+)", text, re.IGNORECASE)
        if company_match:
            attribute = attribute or "company"
            value_text = value_text or canonicalize_value(company_match.group(1))
            value_type = value_type or "organization"

    if "university" in lowered or "studies at" in lowered or "study at" in lowered:
        uni_match = re.search(r"(?:studies at|study at|at)\s+([A-Za-z][A-Za-z\s&'-]*University)", text, re.IGNORECASE)
        if uni_match:
            attribute = attribute or "university"
            value_text = value_text or canonicalize_value(uni_match.group(1))
            value_type = value_type or "organization"

    project_match = re.search(r"\bproject(?:\s+is|\s+called|\s+named)?\s+(?:about\s+[A-Za-z\s]+\s+called\s+)?([A-Za-z][A-Za-z0-9_-]+)", text, re.IGNORECASE)
    called_match = re.search(r"\bcalled\s+([A-Za-z][A-Za-z0-9_-]+)", text, re.IGNORECASE)
    if (project_match or called_match) and (category == "project" or "project" in lowered):
        project_entity = called_match.group(1) if called_match else project_match.group(1)
        entity = entity or canonicalize_entity(project_entity)
        if not attribute or attribute in {"features", "technology_stack", "technology", "details", "overview"}:
            attribute = "summary"
            value_text = canonicalize_value(text[:160])
            value_type = "summary"

    if not attribute:
        if category in {"gpa", "cgpa"}:
            attribute = "cgpa" if category == "gpa" else category
            value_type = "number"
        elif category in {"name", "family_member_name"}:
            attribute = "name"
            value_type = "person_name"
        elif category in {"job_title", "profession", "internship"}:
            attribute = "profession"
            value_type = "profession"
        elif category in {"university", "school"}:
            attribute = category
            value_type = "organization"
        elif category == "project" and entity:
            attribute = "summary"
            value_type = "summary"
        elif domain == "relationships" and entity:
            attribute = "summary"
            value_type = "summary"

    # Fallback: use entity or trace as attribute when no pattern matched.
    # Seed data often stores entity="birthday", entity="favorite_food", etc.
    # which are effectively attributes of the user.
    if not attribute and entity:
        candidate = canonicalize_attribute(entity)
        if candidate and candidate not in FAMILY_ENTITIES:
            attribute = candidate
    if not attribute and trace:
        candidate = canonicalize_attribute(trace)
        if candidate and candidate not in FAMILY_ENTITIES:
            attribute = candidate

    if not entity and domain == "relationships" and trace in FAMILY_ENTITIES:
        entity = trace

    if not entity and attribute in {"cgpa", "gpa", "spoken_languages"}:
        entity = "user"
    if not entity and attribute.startswith("favorite_"):
        entity = "user"
    if not entity and domain == "education" and value_text:
        entity = "user"
    if not entity and domain in {"identity", "health", "preferences", "lifestyle", "other"}:
        entity = "user"
    if not entity and trace:
        entity = trace

    if not value_text:
        value_text = canonicalize_value(text[:120])
    if not value_type:
        value_type = "summary" if len(text.split()) > 8 else "text"

    return {
        "entity": entity,
        "attribute": attribute,
        "value_text": value_text,
        "value_type": canonicalize_value_type(value_type),
        "single_valued": is_single_valued_attribute(attribute),
    }
