"""Tests for Phase 4 (C3): Embedding normalization for consistent L2/cosine metrics.

Verifies that:
- normalize_vector produces unit vectors (L2 norm = 1)
- _serialize_vector normalizes before storing
- L2 distance between normalized vectors relates to cosine similarity
- Zero vectors are handled safely
- Existing search/scoring functions work correctly with normalized vectors
"""

import math
import struct

import pytest

from app.core.config import EMBED_DIM
from app.core.embeddings import normalize_vector
from app.memory.database import (
    _serialize_vector,
    create_node,
    get_node_embedding,
    insert_episode,
    rank_nodes_by_distance,
    search_all_episodes,
    search_within_subtree,
    get_connection,
    get_domains,
    LAYER_DOMAIN,
    LAYER_CATEGORY,
    LAYER_TRACE,
    LAYER_EPISODE,
)
from app.memory.pruner import (
    scored_search_all_episodes,
    scored_search_within_subtree,
)


def _l2_norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = _l2_norm(a)
    nb = _l2_norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# normalize_vector unit tests
# ---------------------------------------------------------------------------

class TestNormalizeVector:
    def test_unit_vector_unchanged(self):
        """A vector already at unit length should stay the same."""
        vec = [1.0] + [0.0] * (EMBED_DIM - 1)
        result = normalize_vector(vec)
        assert abs(_l2_norm(result) - 1.0) < 1e-6

    def test_non_unit_vector_normalized(self):
        """A non-unit vector should become unit length."""
        vec = [3.0, 4.0] + [0.0] * (EMBED_DIM - 2)
        result = normalize_vector(vec)
        assert abs(_l2_norm(result) - 1.0) < 1e-6
        # Direction preserved: 3:4 ratio
        assert abs(result[0] / result[1] - 0.75) < 1e-6

    def test_uniform_vector_normalized(self):
        """A uniform vector should normalize to equal components."""
        vec = [1.0] * EMBED_DIM
        result = normalize_vector(vec)
        assert abs(_l2_norm(result) - 1.0) < 1e-6
        expected_component = 1.0 / math.sqrt(EMBED_DIM)
        assert abs(result[0] - expected_component) < 1e-6

    def test_zero_vector_unchanged(self):
        """A zero vector should be returned unchanged (no division by zero)."""
        vec = [0.0] * EMBED_DIM
        result = normalize_vector(vec)
        assert all(x == 0.0 for x in result)

    def test_negative_values_preserved(self):
        """Negative components should keep their sign after normalization."""
        vec = [-3.0, 4.0] + [0.0] * (EMBED_DIM - 2)
        result = normalize_vector(vec)
        assert result[0] < 0
        assert result[1] > 0
        assert abs(_l2_norm(result) - 1.0) < 1e-6

    def test_large_vector_normalized(self):
        """A vector with large values should normalize correctly."""
        vec = [1000.0] * EMBED_DIM
        result = normalize_vector(vec)
        assert abs(_l2_norm(result) - 1.0) < 1e-6

    def test_small_vector_normalized(self):
        """A vector with tiny values should normalize correctly."""
        vec = [1e-10] * EMBED_DIM
        result = normalize_vector(vec)
        assert abs(_l2_norm(result) - 1.0) < 1e-6

    def test_idempotent(self):
        """Normalizing twice should give the same result."""
        vec = [3.0, 4.0, 5.0] + [0.0] * (EMBED_DIM - 3)
        result1 = normalize_vector(vec)
        result2 = normalize_vector(result1)
        for a, b in zip(result1, result2):
            assert abs(a - b) < 1e-9


# ---------------------------------------------------------------------------
# _serialize_vector normalization tests
# ---------------------------------------------------------------------------

class TestSerializeVectorNormalization:
    def test_stored_vector_is_normalized(self):
        """_serialize_vector should produce a normalized vector in storage."""
        vec = [3.0, 4.0] + [0.0] * (EMBED_DIM - 2)
        blob = _serialize_vector(vec)
        stored = list(struct.unpack(f"{EMBED_DIM}f", blob))
        assert abs(_l2_norm(stored) - 1.0) < 1e-5

    def test_already_normalized_vector_unchanged(self):
        """An already-normalized vector should serialize without change."""
        vec = normalize_vector([1.0, 2.0, 3.0] + [0.0] * (EMBED_DIM - 3))
        blob = _serialize_vector(vec)
        stored = list(struct.unpack(f"{EMBED_DIM}f", blob))
        for a, b in zip(vec, stored):
            assert abs(a - b) < 1e-6


# ---------------------------------------------------------------------------
# L2 distance and cosine relationship for normalized vectors
# ---------------------------------------------------------------------------

class TestL2CosineRelationship:
    """For unit vectors: L2^2 = 2 - 2*cos(theta)."""

    def test_identical_vectors_zero_distance(self):
        """Identical normalized vectors should have L2 distance ~0."""
        vec = normalize_vector([1.0, 2.0, 3.0] + [0.0] * (EMBED_DIM - 3))
        l2_sq = sum((a - b) ** 2 for a, b in zip(vec, vec))
        assert l2_sq < 1e-10

    def test_orthogonal_vectors_sqrt2_distance(self):
        """Orthogonal unit vectors should have L2 distance = sqrt(2)."""
        a = [1.0] + [0.0] * (EMBED_DIM - 1)
        b = [0.0, 1.0] + [0.0] * (EMBED_DIM - 2)
        # Already unit vectors
        l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
        assert abs(l2 - math.sqrt(2)) < 1e-6

    def test_opposite_vectors_distance_2(self):
        """Opposite unit vectors should have L2 distance = 2."""
        a = [1.0] + [0.0] * (EMBED_DIM - 1)
        b = [-1.0] + [0.0] * (EMBED_DIM - 1)
        l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
        assert abs(l2 - 2.0) < 1e-6

    def test_l2_squared_equals_2_minus_2cosine(self):
        """Verify the fundamental relationship: L2^2 = 2 - 2*cos(theta)."""
        a = normalize_vector([1.0, 2.0, 3.0] + [0.0] * (EMBED_DIM - 3))
        b = normalize_vector([4.0, 5.0, 6.0] + [0.0] * (EMBED_DIM - 3))
        l2_sq = sum((x - y) ** 2 for x, y in zip(a, b))
        cos_sim = _cosine_similarity(a, b)
        expected_l2_sq = 2 - 2 * cos_sim
        assert abs(l2_sq - expected_l2_sq) < 1e-6

    def test_l2_bounded_0_to_2_for_unit_vectors(self):
        """L2 distance between unit vectors should be in [0, 2]."""
        import random
        random.seed(42)
        for _ in range(10):
            a = normalize_vector([random.gauss(0, 1) for _ in range(EMBED_DIM)])
            b = normalize_vector([random.gauss(0, 1) for _ in range(EMBED_DIM)])
            l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
            assert 0.0 <= l2 <= 2.0 + 1e-6


# ---------------------------------------------------------------------------
# Database integration: stored embeddings are normalized
# ---------------------------------------------------------------------------

class TestDatabaseNormalization:
    def test_insert_episode_normalizes_embedding(self):
        """Embeddings stored via insert_episode should be unit length."""
        raw_vec = [3.0, 4.0] + [0.0] * (EMBED_DIM - 2)
        ep_id = insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="Test fact",
            embedding=raw_vec,
        )
        stored = get_node_embedding(ep_id)
        assert stored is not None
        assert abs(_l2_norm(stored) - 1.0) < 1e-5

    def test_create_node_normalizes_embedding(self):
        """Embeddings stored via create_node should be unit length."""
        raw_vec = [5.0, 12.0] + [0.0] * (EMBED_DIM - 2)
        node_id = create_node(
            layer=LAYER_DOMAIN,
            label="test_domain",
            content="Test domain",
            embedding=raw_vec,
        )
        stored = get_node_embedding(node_id)
        assert stored is not None
        assert abs(_l2_norm(stored) - 1.0) < 1e-5

    def test_domain_embeddings_normalized_after_insert(self):
        """All internal node embeddings should be normalized after insert."""
        vec = [1.0] * EMBED_DIM  # non-unit vector
        insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="Test fact",
            embedding=vec,
        )
        # Check domain, category, trace nodes
        conn = get_connection()
        rows = conn.execute(
            "SELECT id, layer FROM nodes WHERE layer != 'episode'"
        ).fetchall()
        conn.close()
        for row in rows:
            stored = get_node_embedding(row["id"])
            assert stored is not None
            norm = _l2_norm(stored)
            assert abs(norm - 1.0) < 1e-5, \
                f"{row['layer']} node {row['id']} not normalized: norm={norm}"

    def test_search_with_non_normalized_query_still_works(self):
        """Query vectors passed to search functions get normalized via _serialize_vector."""
        vec = [0.1] * EMBED_DIM
        insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="User likes Python",
            embedding=vec,
        )
        # Pass a non-normalized query — should still work because
        # _serialize_vector normalizes before matching
        raw_query = [0.1] * EMBED_DIM
        results = search_all_episodes(raw_query, top_k=5)
        assert len(results) > 0

    def test_rank_nodes_by_distance_consistent_with_normalized(self):
        """rank_nodes_by_distance should give consistent results with normalized vectors."""
        # Insert two domains with different embeddings
        vec_a = normalize_vector([1.0, 0.0] + [0.0] * (EMBED_DIM - 2))
        vec_b = normalize_vector([0.0, 1.0] + [0.0] * (EMBED_DIM - 2))
        insert_episode(
            domain_label="domain_a",
            category_label="cat",
            trace_label="trace",
            content="Fact A",
            embedding=vec_a,
        )
        insert_episode(
            domain_label="domain_b",
            category_label="cat",
            trace_label="trace",
            content="Fact B",
            embedding=vec_b,
        )
        domains = get_domains()
        # Query closer to domain_a
        query = normalize_vector([0.9, 0.1] + [0.0] * (EMBED_DIM - 2))
        ranked = rank_nodes_by_distance(domains, query)
        assert len(ranked) >= 2
        # domain_a should be closer
        domain_a_entry = next(r for r in ranked if "domain_a" in r["label"])
        domain_b_entry = next(r for r in ranked if "domain_b" in r["label"])
        assert domain_a_entry["distance"] < domain_b_entry["distance"]


# ---------------------------------------------------------------------------
# Scoring with normalized vectors
# ---------------------------------------------------------------------------

class TestScoringWithNormalizedVectors:
    def test_scored_search_returns_bounded_distances(self):
        """With normalized vectors, distances in scored search should be bounded."""
        vec = [0.1] * EMBED_DIM
        insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="User likes coding",
            embedding=vec,
        )
        results = scored_search_all_episodes(normalize_vector(vec), top_k=5)
        assert len(results) > 0
        for r in results:
            assert r["score"] >= 0.0
            assert r["score"] <= 1.0

    def test_similar_vectors_get_high_score(self):
        """Near-identical normalized vectors should produce high scores."""
        vec = normalize_vector([1.0, 2.0, 3.0] + [0.0] * (EMBED_DIM - 3))
        insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="Important fact",
            embedding=vec,
            importance=0.8,
        )
        results = scored_search_all_episodes(vec, top_k=5)
        assert len(results) > 0
        # Same vector query should give near-perfect relevance
        assert results[0]["score"] > 0.5
