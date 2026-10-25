"""Synonym-based query expansion tests, ported from v1 backend/tests/test_query_expansion.py."""

from lihme.recall.synonyms import SYNONYM_MAP, expand_query


class TestExpandQuery:
    """Tests for the expand_query function behavior."""

    def test_cgpa_expands_and_preserves_original_token(self):
        result = expand_query("what is my CGPA")
        assert "CGPA" in result
        assert "cumulative grade point average" in result

    def test_cgpa_uppercase_expands(self):
        result = expand_query("CGPA")
        assert "cumulative grade point average" in result

    def test_cgpa_lowercase_expands(self):
        result = expand_query("cgpa")
        assert "cumulative grade point average" in result

    def test_cgpa_mixed_case_expands(self):
        result = expand_query("Cgpa")
        assert "cumulative grade point average" in result

    def test_no_op_for_unknown_query(self):
        result = expand_query("what is my name")
        assert result == "what is my name"

    def test_dob_and_uni_both_expand(self):
        result = expand_query("what is my dob and uni")
        assert "date of birth" in result
        assert "university" in result

    def test_developer_does_not_trigger_dev(self):
        """Full-word 'developer' must NOT trigger 'dev' expansion (only exact token match)."""
        result = expand_query("I am a developer")
        assert result == "I am a developer"

    def test_cgpa_with_question_mark_expands(self):
        """Punctuation adjacent to token must be stripped before lookup."""
        result = expand_query("my CGPA?")
        assert "cumulative grade point average" in result

    def test_bday_expands_to_birthday(self):
        result = expand_query("when is my bday")
        assert "birthday" in result

    def test_dob_expands_to_date_of_birth(self):
        result = expand_query("my DOB")
        assert "date of birth" in result

    def test_original_query_not_mutated(self):
        """The original query casing must be preserved in the output."""
        original = "what is my CGPA"
        result = expand_query(original)
        assert result.startswith(original)

    def test_no_expansion_returns_identical_string(self):
        query = "hello world"
        result = expand_query(query)
        assert result is query or result == query

    def test_single_token_no_match(self):
        result = expand_query("python")
        assert result == "python"

    def test_expansion_appended_after_original(self):
        """Expansion text must come after the original query."""
        result = expand_query("what is my gpa")
        assert result.startswith("what is my gpa")

    def test_multiple_tokens_only_matching_ones_expand(self):
        result = expand_query("check my sem and proj")
        assert "semester" in result
        assert "project" in result

    def test_comma_adjacent_token_expands(self):
        result = expand_query("sem, and hw")
        assert "semester" in result
        assert "homework" in result

    def test_period_adjacent_token_expands(self):
        result = expand_query("my hw.")
        assert "homework" in result

    def test_tech_tokens_expand(self):
        result = expand_query("my ml and ai work")
        assert "machine learning" in result
        assert "artificial intelligence" in result

    def test_fav_expands_to_favorite(self):
        result = expand_query("what is my fav food")
        assert "favorite" in result

    def test_lang_expands(self):
        result = expand_query("my fav lang")
        assert "language" in result

    def test_repo_expands(self):
        result = expand_query("show my repo")
        assert "repository" in result

    def test_db_expands(self):
        result = expand_query("what db do I use")
        assert "database" in result

    def test_empty_query_returns_unchanged(self):
        result = expand_query("")
        assert result == ""

    def test_whitespace_only_returns_unchanged(self):
        result = expand_query("   ")
        # Whitespace-only: no tokens with content, returns original
        assert "   " in result or result.strip() == ""


class TestSynonymMapCoverage:
    """Tests verifying SYNONYM_MAP structure and coverage."""

    def test_minimum_size(self):
        assert len(SYNONYM_MAP) >= 20

    def test_education_keys_present(self):
        required = {"cgpa", "gpa", "uni", "hw", "sem", "dept"}
        assert required.issubset(SYNONYM_MAP.keys())

    def test_personal_keys_present(self):
        required = {"dob", "bday", "bro", "sis"}
        assert required.issubset(SYNONYM_MAP.keys())

    def test_tech_keys_present(self):
        required = {"dev", "ml", "ai", "api", "db", "repo"}
        assert required.issubset(SYNONYM_MAP.keys())

    def test_preferences_keys_present(self):
        required = {"fav", "fave", "lang", "tech"}
        assert required.issubset(SYNONYM_MAP.keys())

    def test_all_keys_lowercase(self):
        assert all(k == k.lower() for k in SYNONYM_MAP)

    def test_all_values_non_empty_strings(self):
        assert all(isinstance(v, str) and len(v) > 0 for v in SYNONYM_MAP.values())

    def test_total_count_is_26(self):
        assert len(SYNONYM_MAP) == 26


def test_birthday_expands_to_born():
    assert "born" in expand_query("when is my birthday")
