"""Rigorous tests for Phase 2 (M3): Case-insensitive label normalization.

Tests that find_node, insert_episode, find_episode_by_metadata, and
find_trace_by_episode_metadata all normalize labels so that case/formatting
differences never create duplicate nodes.
"""

import pytest

from app.core.config import EMBED_DIM
from app.memory.canonical import normalize_label
from app.memory.pruner import _simple_singularize
from app.memory.database import (
    LAYER_CATEGORY,
    LAYER_DOMAIN,
    LAYER_EPISODE,
    LAYER_TRACE,
    create_node,
    find_episode_by_metadata,
    find_node,
    find_trace_by_episode_metadata,
    get_connection,
    insert_episode,
)

DUMMY_EMBEDDING = [0.1] * EMBED_DIM


# ---------------------------------------------------------------------------
# normalize_label unit tests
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
# find_node normalization
# ---------------------------------------------------------------------------

class TestFindNodeNormalization:
    def test_finds_lowercase_node_with_uppercase_query(self):
        """A node stored as 'relationships' should be found with 'Relationships'."""
        create_node(LAYER_DOMAIN, "relationships", "relationships", DUMMY_EMBEDDING)

        result = find_node(LAYER_DOMAIN, "Relationships")
        assert result is not None
        assert result["label"] == "relationships"

    def test_finds_uppercase_node_with_lowercase_query(self):
        """create_node normalizes labels, so 'EDUCATION' is stored as 'education'."""
        create_node(LAYER_DOMAIN, "EDUCATION", "EDUCATION", DUMMY_EMBEDDING)

        result = find_node(LAYER_DOMAIN, "education")
        assert result is not None
        assert result["label"] == "education"

    def test_finds_node_with_different_formatting(self):
        """A node stored as 'personal_info' should be found with 'Personal Info'."""
        create_node(LAYER_DOMAIN, "personal_info", "personal_info", DUMMY_EMBEDDING)

        result = find_node(LAYER_DOMAIN, "Personal Info")
        assert result is not None

    def test_finds_child_node_with_case_difference(self):
        """Category lookup under a parent should also be case-insensitive."""
        dom_id = create_node(LAYER_DOMAIN, "education", "education", DUMMY_EMBEDDING)
        create_node(LAYER_CATEGORY, "academic_performance", "academic", DUMMY_EMBEDDING, parent_id=dom_id)

        result = find_node(LAYER_CATEGORY, "Academic Performance", parent_id=dom_id)
        assert result is not None
        assert result["label"] == "academic_performance"

    def test_returns_none_for_nonexistent_node(self):
        result = find_node(LAYER_DOMAIN, "nonexistent_domain")
        assert result is None

    def test_respects_parent_id_constraint(self):
        """Nodes with same label under different parents are distinct."""
        dom1 = create_node(LAYER_DOMAIN, "work", "work", DUMMY_EMBEDDING)
        dom2 = create_node(LAYER_DOMAIN, "hobbies", "hobbies", DUMMY_EMBEDDING)
        create_node(LAYER_CATEGORY, "skills", "skills", DUMMY_EMBEDDING, parent_id=dom1)
        create_node(LAYER_CATEGORY, "skills", "skills", DUMMY_EMBEDDING, parent_id=dom2)

        r1 = find_node(LAYER_CATEGORY, "Skills", parent_id=dom1)
        r2 = find_node(LAYER_CATEGORY, "Skills", parent_id=dom2)
        assert r1 is not None
        assert r2 is not None
        assert r1["id"] != r2["id"]


# ---------------------------------------------------------------------------
# insert_episode normalization (no duplicate nodes)
# ---------------------------------------------------------------------------

class TestInsertEpisodeNormalization:
    def test_same_domain_different_case_reuses_node(self):
        """Inserting with 'Education' then 'education' should NOT create two domains."""
        insert_episode(
            domain_label="Education",
            category_label="grades",
            trace_label="cgpa",
            content="User CGPA is 8.7",
            embedding=DUMMY_EMBEDDING,
        )
        insert_episode(
            domain_label="education",
            category_label="grades",
            trace_label="cgpa",
            content="User got 9.0 in semester 6",
            embedding=DUMMY_EMBEDDING,
        )

        conn = get_connection()
        domains = conn.execute(
            "SELECT DISTINCT label FROM nodes WHERE layer = 'domain'"
        ).fetchall()
        conn.close()

        assert len(domains) == 1, f"Expected 1 domain, got {len(domains)}: {[d['label'] for d in domains]}"

    def test_same_category_different_case_reuses_node(self):
        """'Academic Performance' and 'academic_performance' should be one category."""
        insert_episode(
            domain_label="education",
            category_label="Academic Performance",
            trace_label="grades",
            content="CGPA is 8.7",
            embedding=DUMMY_EMBEDDING,
        )
        insert_episode(
            domain_label="education",
            category_label="academic_performance",
            trace_label="grades",
            content="Semester 5 GPA was 9.1",
            embedding=DUMMY_EMBEDDING,
        )

        conn = get_connection()
        cats = conn.execute(
            "SELECT DISTINCT label FROM nodes WHERE layer = 'category'"
        ).fetchall()
        conn.close()

        assert len(cats) == 1, f"Expected 1 category, got {len(cats)}: {[c['label'] for c in cats]}"

    def test_same_trace_different_case_reuses_node(self):
        """'CGPA' and 'cgpa' should resolve to the same trace node."""
        insert_episode(
            domain_label="education",
            category_label="grades",
            trace_label="CGPA",
            content="CGPA is 8.7",
            embedding=DUMMY_EMBEDDING,
        )
        insert_episode(
            domain_label="education",
            category_label="grades",
            trace_label="cgpa",
            content="CGPA improved to 8.9",
            embedding=DUMMY_EMBEDDING,
        )

        conn = get_connection()
        traces = conn.execute(
            "SELECT DISTINCT label FROM nodes WHERE layer = 'trace'"
        ).fetchall()
        conn.close()

        assert len(traces) == 1, f"Expected 1 trace, got {len(traces)}: {[t['label'] for t in traces]}"

    def test_multiple_episodes_under_same_normalized_path(self):
        """Multiple inserts with varying case should all land under one branch."""
        cases = [
            ("Relationships", "Family", "Siblings"),
            ("relationships", "family", "siblings"),
            ("RELATIONSHIPS", "FAMILY", "SIBLINGS"),
            ("Relationships", "family", "Siblings"),
        ]
        for dom, cat, trace in cases:
            insert_episode(
                domain_label=dom,
                category_label=cat,
                trace_label=trace,
                content=f"Test content from {dom}/{cat}/{trace}",
                embedding=DUMMY_EMBEDDING,
            )

        conn = get_connection()
        domains = conn.execute("SELECT * FROM nodes WHERE layer = 'domain'").fetchall()
        categories = conn.execute("SELECT * FROM nodes WHERE layer = 'category'").fetchall()
        traces = conn.execute("SELECT * FROM nodes WHERE layer = 'trace'").fetchall()
        episodes = conn.execute("SELECT * FROM nodes WHERE layer = 'episode'").fetchall()
        conn.close()

        assert len(domains) == 1, f"Expected 1 domain, got {len(domains)}"
        assert len(categories) == 1, f"Expected 1 category, got {len(categories)}"
        assert len(traces) == 1, f"Expected 1 trace, got {len(traces)}"
        assert len(episodes) == 4, f"Expected 4 episodes, got {len(episodes)}"

    def test_labels_stored_as_normalized_form(self):
        """Stored labels should be the normalized form, not the raw input."""
        insert_episode(
            domain_label="Personal Info",
            category_label="Basic Details",
            trace_label="Full Name",
            content="User's name is Aarav",
            embedding=DUMMY_EMBEDDING,
        )

        conn = get_connection()
        dom = conn.execute("SELECT label FROM nodes WHERE layer = 'domain'").fetchone()
        cat = conn.execute("SELECT label FROM nodes WHERE layer = 'category'").fetchone()
        trace = conn.execute("SELECT label FROM nodes WHERE layer = 'trace'").fetchone()
        conn.close()

        assert dom["label"] == "personal_info"
        assert cat["label"] == "basic_details"
        assert trace["label"] == "full_name"

    def test_special_chars_in_labels(self):
        """Labels with special characters should normalize cleanly."""
        insert_episode(
            domain_label="Hobbies & Interests!",
            category_label="Video-Games",
            trace_label="Favorite/RPGs",
            content="User likes Elden Ring",
            embedding=DUMMY_EMBEDDING,
        )

        conn = get_connection()
        dom = conn.execute("SELECT label FROM nodes WHERE layer = 'domain'").fetchone()
        cat = conn.execute("SELECT label FROM nodes WHERE layer = 'category'").fetchone()
        trace = conn.execute("SELECT label FROM nodes WHERE layer = 'trace'").fetchone()
        conn.close()

        assert dom["label"] == "hobbies_interests"
        assert cat["label"] == "video_games"
        assert trace["label"] == "favorite_rpgs"


# ---------------------------------------------------------------------------
# find_episode_by_metadata normalization
# ---------------------------------------------------------------------------

class TestFindEpisodeByMetadataNormalization:
    def test_finds_episode_with_different_domain_case(self):
        """Querying with 'Education' should find episodes stored under 'education'."""
        insert_episode(
            domain_label="education",
            category_label="grades",
            trace_label="cgpa",
            content="User CGPA is 8.7",
            embedding=DUMMY_EMBEDDING,
            entity="user",
            attribute="cgpa",
        )

        results = find_episode_by_metadata("Education", "user", "cgpa")
        assert len(results) >= 1
        assert any("8.7" in r["content"] for r in results)

    def test_finds_episode_with_formatted_domain(self):
        """Querying with 'Personal Info' should match 'personal_info' domain."""
        insert_episode(
            domain_label="personal_info",
            category_label="basics",
            trace_label="name",
            content="User's name is Aarav",
            embedding=DUMMY_EMBEDDING,
            entity="user",
            attribute="name",
        )

        results = find_episode_by_metadata("Personal Info", "user", "name")
        assert len(results) >= 1


# ---------------------------------------------------------------------------
# find_trace_by_episode_metadata normalization
# ---------------------------------------------------------------------------

class TestFindTraceByMetadataNormalization:
    def test_finds_trace_with_different_domain_case(self):
        insert_episode(
            domain_label="education",
            category_label="grades",
            trace_label="cgpa",
            content="User CGPA is 8.7",
            embedding=DUMMY_EMBEDDING,
            entity="user",
            attribute="cgpa",
        )

        result = find_trace_by_episode_metadata("EDUCATION", "user", "cgpa")
        assert result is not None
        assert result["layer"] == "trace"

    def test_returns_none_when_no_match(self):
        result = find_trace_by_episode_metadata("nonexistent", "user", "cgpa")
        assert result is None


# ---------------------------------------------------------------------------
# Edge cases and regression tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_pre_normalization_node_still_found(self):
        """Nodes created with raw labels (pre-normalization) should still be findable.

        This tests the fallback path in find_node that tries the raw label
        when the normalized label doesn't match.
        """
        # Manually create a node with a non-normalized label (simulating old data)
        conn = get_connection()
        cursor = conn.execute(
            "INSERT INTO nodes (layer, label, content, importance) VALUES (?, ?, ?, ?)",
            (LAYER_DOMAIN, "OldFormat_Domain", "OldFormat_Domain", 0.5),
        )
        node_id = cursor.lastrowid
        # Insert a dummy embedding
        from app.memory.database import _serialize_vector
        conn.execute(
            "INSERT INTO node_vectors (id, embedding) VALUES (?, ?)",
            (node_id, _serialize_vector(DUMMY_EMBEDDING)),
        )
        conn.commit()
        conn.close()

        # The normalized form "oldformat_domain" won't match "OldFormat_Domain"
        # but the fallback should find it with the raw label
        result = find_node(LAYER_DOMAIN, "OldFormat_Domain")
        assert result is not None
        assert result["id"] == node_id

    def test_empty_label_does_not_crash(self):
        """Empty labels should not cause errors."""
        result = find_node(LAYER_DOMAIN, "")
        assert result is None

    def test_numeric_label_normalization(self):
        """Labels like 'F1' should normalize to 'f1' and deduplicate."""
        insert_episode(
            domain_label="preferences",
            category_label="sports",
            trace_label="F1",
            content="Supports Ferrari in F1",
            embedding=DUMMY_EMBEDDING,
        )
        insert_episode(
            domain_label="preferences",
            category_label="sports",
            trace_label="f1",
            content="Watches every F1 race",
            embedding=DUMMY_EMBEDDING,
        )

        conn = get_connection()
        traces = conn.execute(
            "SELECT DISTINCT label FROM nodes WHERE layer = 'trace'"
        ).fetchall()
        conn.close()

        assert len(traces) == 1
        assert traces[0]["label"] == "f1"

    def test_create_node_normalizes_domain_label(self):
        """create_node should normalize labels for non-episode layers."""
        node_id = create_node(LAYER_DOMAIN, "My Domain!", "content", DUMMY_EMBEDDING)

        conn = get_connection()
        row = conn.execute("SELECT label FROM nodes WHERE id = ?", (node_id,)).fetchone()
        conn.close()

        assert row["label"] == "my_domain"

    def test_create_node_skips_normalization_for_episodes(self):
        """Episode labels should not be normalized by create_node (they are trace labels)."""
        dom_id = create_node(LAYER_DOMAIN, "test", "test", DUMMY_EMBEDDING)
        cat_id = create_node(LAYER_CATEGORY, "cat", "cat", DUMMY_EMBEDDING, parent_id=dom_id)
        trace_id = create_node(LAYER_TRACE, "trace", "trace", DUMMY_EMBEDDING, parent_id=cat_id)
        ep_id = create_node(LAYER_EPISODE, "trace", "Some content", DUMMY_EMBEDDING, parent_id=trace_id)

        conn = get_connection()
        row = conn.execute("SELECT label FROM nodes WHERE id = ?", (ep_id,)).fetchone()
        conn.close()

        # Episode label is kept as-is (already normalized by insert_episode caller)
        assert row["label"] == "trace"

    def test_concurrent_inserts_same_normalized_label(self):
        """Multiple inserts for same normalized path should not create duplicates."""
        for i in range(10):
            case = "Education" if i % 2 == 0 else "education"
            insert_episode(
                domain_label=case,
                category_label="Performance",
                trace_label="Grades",
                content=f"Fact #{i}",
                embedding=DUMMY_EMBEDDING,
            )

        conn = get_connection()
        domains = conn.execute("SELECT * FROM nodes WHERE layer = 'domain'").fetchall()
        categories = conn.execute("SELECT * FROM nodes WHERE layer = 'category'").fetchall()
        traces = conn.execute("SELECT * FROM nodes WHERE layer = 'trace'").fetchall()
        episodes = conn.execute("SELECT * FROM nodes WHERE layer = 'episode'").fetchall()
        conn.close()

        assert len(domains) == 1
        assert len(categories) == 1
        assert len(traces) == 1
        assert len(episodes) == 10


# ---------------------------------------------------------------------------
# _simple_singularize unit tests (inflect-based)
# ---------------------------------------------------------------------------

class TestSimpleSingularize:
    def test_irregular_children(self):
        assert _simple_singularize("children") == "child"

    def test_irregular_people(self):
        assert _simple_singularize("people") == "person"

    def test_irregular_feet(self):
        assert _simple_singularize("feet") == "foot"

    def test_class_not_over_stripped(self):
        assert _simple_singularize("class") == "class"

    def test_address_not_over_stripped(self):
        assert _simple_singularize("address") == "address"

    def test_already_singular_unchanged(self):
        assert _simple_singularize("hobby") == "hobby"

    def test_regular_plural_singularized(self):
        assert _simple_singularize("sports") == "sport"
