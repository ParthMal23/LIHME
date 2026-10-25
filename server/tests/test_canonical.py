"""Canonical helper tests, ported from v1 backend/tests.

Sources (DB-, extractor- and pruner-dependent tests were not ported):
- test_metadata_validation.py: TestEntityToAttributeFallback,
  TestSingleValuedAttributes, TestRegexInferenceStillWorks
- test_label_normalization.py: TestNormalizeLabel
"""

from lihme.canonical import (
    infer_metadata_from_memory,
    is_single_valued_attribute,
    normalize_label,
)


# ---------------------------------------------------------------------------
# normalize_label
# ---------------------------------------------------------------------------

class TestNormalizeLabel:
    def test_lowercase(self):
        assert normalize_label("Relationships") == "relationships"

    def test_uppercase(self):
        assert normalize_label("EDUCATION") == "education"

    def test_mixed_case(self):
        assert normalize_label("Personal Info") == "personal_info"

    def test_strips_whitespace(self):
        assert normalize_label("  hobbies  ") == "hobbies"

    def test_replaces_hyphens(self):
        assert normalize_label("self-improvement") == "self_improvement"

    def test_replaces_slashes(self):
        assert normalize_label("work/career") == "work_career"

    def test_collapses_underscores(self):
        assert normalize_label("my__label") == "my_label"

    def test_strips_special_characters(self):
        assert normalize_label("hobbies & interests!") == "hobbies_interests"

    def test_empty_string(self):
        assert normalize_label("") == ""

    def test_numeric_labels(self):
        assert normalize_label("F1") == "f1"


# ---------------------------------------------------------------------------
# Entity-to-attribute fallback
# ---------------------------------------------------------------------------

class TestEntityToAttributeFallback:
    """When no regex pattern matches, entity should become the attribute."""

    def test_birthday_entity_becomes_attribute(self):
        result = infer_metadata_from_memory(
            "The user's birthday is on March 15th",
            trace_label="birth_date",
            domain_label="identity",
        )
        assert result["attribute"] != "", "attribute should not be empty"
        assert "birth" in result["attribute"]

    def test_allergy_entity_becomes_attribute(self):
        result = infer_metadata_from_memory(
            "The user is allergic to peanuts",
            trace_label="food_allergy",
            domain_label="health",
        )
        assert result["attribute"] == "food_allergy"

    def test_sleep_schedule_entity_becomes_attribute(self):
        result = infer_metadata_from_memory(
            "The user typically sleeps at 1 AM and wakes up at 8 AM",
            trace_label="sleep_schedule",
            domain_label="health",
        )
        assert result["attribute"] == "sleep_schedule"

    def test_gaming_setup_entity_becomes_attribute(self):
        result = infer_metadata_from_memory(
            "The user has a custom PC with RTX 3060 and Ryzen 5 5600X",
            trace_label="gaming_setup",
            domain_label="preferences",
        )
        assert result["attribute"] == "gaming_setup"

    def test_vehicle_entity_becomes_attribute(self):
        result = infer_metadata_from_memory(
            "The user rides a Royal Enfield Classic 350 on campus",
            trace_label="vehicle",
            domain_label="lifestyle",
        )
        assert result["attribute"] == "vehicle"

    def test_f1_team_entity_becomes_attribute(self):
        result = infer_metadata_from_memory(
            "The user supports McLaren in Formula 1",
            trace_label="f1_team",
            domain_label="preferences",
        )
        assert result["attribute"] == "f1_team"

    def test_family_entity_does_not_become_attribute(self):
        """Family entities (mother, father, etc.) should NOT become attributes."""
        result = infer_metadata_from_memory(
            "The user's mother is a teacher",
            trace_label="mother",
            domain_label="relationships",
            category_label="family",
        )
        # attribute should be "summary" (from relationships fallback), not "mother"
        assert result["attribute"] != "mother"

    def test_programming_languages_entity_becomes_attribute(self):
        result = infer_metadata_from_memory(
            "The user is proficient in Python, JavaScript, Java, and C++",
            trace_label="programming_languages",
            domain_label="work",
        )
        assert result["attribute"] == "programming_languages"

    def test_trace_used_when_entity_empty(self):
        """When entity is empty, trace should be used as attribute fallback."""
        result = infer_metadata_from_memory(
            "The user does freelance web development on Fiverr on weekends",
            trace_label="freelance_work",
            domain_label="work",
        )
        assert result["attribute"] != ""

    def test_project_entity_gets_summary_attribute(self):
        """Project entities should get 'summary' attribute via existing logic."""
        result = infer_metadata_from_memory(
            "The user's major project is about hierarchical memory for LLMs called LIHME",
            trace_label="major_project",
            category_label="project",
            domain_label="work",
        )
        assert result["attribute"] == "summary"


# ---------------------------------------------------------------------------
# Single-valued attribute detection
# ---------------------------------------------------------------------------

class TestSingleValuedAttributes:
    def test_standard_single_valued(self):
        for attr in ["name", "age", "cgpa", "birthday", "university", "profession"]:
            assert is_single_valued_attribute(attr), f"{attr} should be single-valued"

    def test_newly_added_single_valued(self):
        for attr in ["nickname", "origin_city", "mother_tongue", "sleep_schedule",
                      "morning_routine", "vehicle", "eyesight", "gaming_setup",
                      "dream_destination", "career_goal", "academic_year"]:
            assert is_single_valued_attribute(attr), f"{attr} should be single-valued"

    def test_favorite_wildcard(self):
        for attr in ["favorite_food", "favorite_color", "favorite_xyz"]:
            assert is_single_valued_attribute(attr), f"{attr} should be single-valued"

    def test_multi_valued_attributes(self):
        for attr in ["programming_languages", "frameworks", "cricket", "running",
                      "photography", "reading", "tech_opinion"]:
            assert not is_single_valued_attribute(attr), f"{attr} should NOT be single-valued"


# ---------------------------------------------------------------------------
# Regex-based inference still works
# ---------------------------------------------------------------------------

class TestRegexInferenceStillWorks:
    def test_name_inference(self):
        result = infer_metadata_from_memory("The user's name is Aarav Mehta")
        assert result["attribute"] == "name"
        assert "aarav" in result["value_text"]

    def test_cgpa_inference(self):
        result = infer_metadata_from_memory("The user has a CGPA of 8.7")
        assert result["attribute"] == "cgpa"
        assert result["value_text"] == "8.7"

    def test_age_inference(self):
        result = infer_metadata_from_memory("The user is 22 years old")
        assert result["attribute"] == "age"
        assert result["value_text"] == "22"

    def test_favorite_food_inference(self):
        result = infer_metadata_from_memory(
            "The user's favorite food is butter chicken with garlic naan"
        )
        assert result["attribute"] == "favorite_food"
        assert result["single_valued"]

    def test_profession_inference(self):
        result = infer_metadata_from_memory("The user works as a backend engineer")
        assert result["attribute"] == "profession"

    def test_university_inference(self):
        result = infer_metadata_from_memory(
            "The user studies at Northbridge University",
            domain_label="education",
        )
        assert result["attribute"] == "university"


def test_normalize_fact_value_dates():
    from lihme.canonical import normalize_fact_value as n

    assert n("12 August 2004", "text", "birth_date") == "2004-08-12"
    assert n("2004-08-12", "date", "x") == "2004-08-12"
    assert n("Aug 12, 2004", "text", "x") == "2004-08-12"
    assert n("sometime in May", "date", "start_date") == "sometime in May"
    assert n("31 February 2004", "date", "birth_date") == "31 February 2004"
    assert n("Pune", 7, "city") == "pune"
    assert n("The Northbridge University", "text", "university") == "northbridge_university"
