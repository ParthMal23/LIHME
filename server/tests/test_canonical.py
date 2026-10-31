"""Canonical helper tests, ported from v1 backend/tests.

Sources (DB-, extractor- and pruner-dependent tests were not ported):
- test_metadata_validation.py: TestEntityToAttributeFallback,
  TestSingleValuedAttributes, TestRegexInferenceStillWorks
- test_label_normalization.py: TestNormalizeLabel
"""

from lihme.canonical import (
    infer_metadata_from_memory,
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


def test_content_words_skip_short_and_stopwords():
    from lihme.canonical import content_words

    assert content_words("The cat_and the Hat in a box") == {"cat", "hat", "box"}


# ---------------------------------------------------------------------------
# Unicode and symbol-bearing labels (review finding C3)
# ---------------------------------------------------------------------------

import pytest  # noqa: E402

from lihme.canonical import canonicalize_attribute, canonicalize_entity, canonicalize_value  # noqa: E402


@pytest.mark.parametrize("raw, want", [
    ("Zoë", "zoë"), ("São Paulo", "são_paulo"), ("C++", "c++"), ("C#", "c#"),
    ("José", "josé"), ("Müller", "müller"), ("Straße", "strasse"),
    ("ＦＵＬＬ width", "full_width"), ("tab\tsep", "tab_sep"),
])
def test_normalize_label_unicode_and_symbols(raw, want):
    assert normalize_label(raw) == want


def test_cpp_and_csharp_differ():
    assert canonicalize_value("C++") != canonicalize_value("C#")


@pytest.mark.parametrize("raw", ["पुणे", "東京", "Москва", "القاهرة"])
def test_non_latin_scripts_survive(raw):
    out = canonicalize_value(raw)
    assert out and out == normalize_label(raw)
    assert canonicalize_entity(raw) and canonicalize_attribute(raw)


def test_devanagari_keeps_vowel_signs():
    assert normalize_label("पुणे") == "पुणे"


@pytest.mark.parametrize("raw, want", [
    ("the Kestrel Labs", "kestrel_labs"), ("data/science", "data_science"), ("full-time", "full_time"),
    ("don't", "dont"), ("a.b,c!", "abc"), ("__x__", "x"), ("8.4", "8.4"), ("-3", "-3"),
])
def test_ascii_behaviour_unchanged(raw, want):
    assert canonicalize_value(raw) == want


def test_content_words_unicode_casefold():
    from lihme.canonical import content_words

    assert content_words("Frau MÜLLER, São Paulo") == {"frau", "müller", "são", "paulo"}
    assert content_words("the chess_club 2024") == {"chess", "club"}


def test_person_entity_keys():
    from lihme.canonical import person_entity, split_entity
    assert canonicalize_entity("Friend:Kabir") == "friend:kabir"
    assert canonicalize_entity("Mom: Rosa Diaz") == "mother:rosa"
    assert canonicalize_entity("friend:") == "friend" and canonicalize_entity("user:kabir") == "user"
    assert person_entity("sister", "") == "sister"
    assert split_entity("friend:kabir") == ("friend", "kabir") and split_entity("friend") == ("friend", None)
