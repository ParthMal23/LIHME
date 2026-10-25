"""What the model does not write: per-attribute topic path, importance, value type and statement."""

from __future__ import annotations

from types import MappingProxyType

ENTITIES = ("user", "mother", "father", "sister", "brother", "friend", "partner", "child", "other_person")

# attribute -> (topic_path, importance); importance follows the old prompt's guide.
_TABLE = {
    "name": (("Identity",), 0.9),
    "age": (("Identity",), 0.7),
    "birth_date": (("Identity",), 0.9),
    "city": (("Identity", "Residence"), 0.8),
    "hometown": (("Identity", "Hometown"), 0.6),
    "university": (("Education",), 0.8),
    "degree": (("Education",), 0.6),
    "year": (("Education",), 0.6),
    "cgpa": (("Education", "Grades"), 0.6),
    "profession": (("Work",), 0.8),
    "company": (("Work",), 0.8),
    "project": (("Work", "Projects"), 0.5),
    "programming_languages": (("Work", "Skills"), 0.5),
    "hobby": (("Lifestyle", "Hobbies"), 0.4),
    "allergy": (("Health",), 0.7),
    "diet": (("Health", "Diet"), 0.6),
    "favorite_food": (("Preferences", "Food"), 0.4),
    "favorite_movie": (("Preferences", "Movies"), 0.4),
    "favorite_music": (("Preferences", "Music"), 0.4),
    "favorite_sport": (("Preferences", "Sports"), 0.4),
    "routine": (("Lifestyle", "Routine"), 0.4),
    "travel_mode": (("Lifestyle", "Travel"), 0.4),
    "visited_place": (("Lifestyle", "Travel"), 0.4),
}
ATTRIBUTES = MappingProxyType(_TABLE)
ATTRIBUTE_ENUM = (*_TABLE, "other")
NUMERIC = frozenset({"age", "year", "cgpa"})


def describe(entity: str, attribute: str, value: str) -> tuple[tuple[str, ...], float, str, str]:
    """Return (topic_path, importance, value_type, statement) for a validated entity/attribute pair."""
    topics, importance = _TABLE[attribute]
    if entity != "user":
        topics = ("Family",)
    vtype = "date" if attribute.endswith("_date") else "number" if attribute in NUMERIC else "text"
    subject = "The user" if entity == "user" else f"The user's {entity.replace('_', ' ')}"
    return topics, importance, vtype, f"{subject}'s {attribute.replace('_', ' ')} is {value.strip()}."
