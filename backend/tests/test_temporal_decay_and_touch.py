"""Rigorous tests for Phase 3 (C2 + H4):
- C2: last_accessed only updated on actual use (touch_episodes), not on search
- H4: temporal_decay uses UTC-aware datetimes
"""

import math
from datetime import datetime, timedelta, timezone

import pytest

from app.core.config import EMBED_DIM
from app.memory.database import (
    create_node,
    get_connection,
    insert_episode,
    search_all_episodes,
    search_within_subtree,
    touch_episodes,
    LAYER_DOMAIN,
    LAYER_CATEGORY,
    LAYER_TRACE,
    LAYER_EPISODE,
    _serialize_vector,
)
from app.memory.pruner import (
    DECAY_HALF_LIFE_DAYS,
    composite_score,
    scored_search_all_episodes,
    scored_search_within_subtree,
    temporal_decay,
)

DUMMY_EMBEDDING = [0.1] * EMBED_DIM


# ---------------------------------------------------------------------------
# H4: temporal_decay UTC tests
# ---------------------------------------------------------------------------

class TestTemporalDecayUTC:
    def test_just_accessed_returns_near_one(self):
        """A timestamp from right now should give decay ~1.0."""
        now_utc = datetime.now(timezone.utc).isoformat()
        decay = temporal_decay(now_utc)
        assert decay > 0.99

    def test_half_life_returns_half(self):
        """A timestamp from DECAY_HALF_LIFE_DAYS ago should give decay ~0.5."""
        past = datetime.now(timezone.utc) - timedelta(days=DECAY_HALF_LIFE_DAYS)
        decay = temporal_decay(past.isoformat())
        assert abs(decay - 0.5) < 0.01

    def test_double_half_life_returns_quarter(self):
        """Two half-lives ago should give decay ~0.25."""
        past = datetime.now(timezone.utc) - timedelta(days=DECAY_HALF_LIFE_DAYS * 2)
        decay = temporal_decay(past.isoformat())
        assert abs(decay - 0.25) < 0.01

    def test_naive_timestamp_treated_as_utc(self):
        """Naive timestamps (from SQLite CURRENT_TIMESTAMP) should be treated as UTC."""
        # SQLite CURRENT_TIMESTAMP returns naive UTC
        naive_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        decay = temporal_decay(naive_now)
        assert decay > 0.99

    def test_naive_old_timestamp_decays_correctly(self):
        """A naive timestamp from 30 days ago should give ~0.5 decay."""
        past = datetime.now(timezone.utc) - timedelta(days=DECAY_HALF_LIFE_DAYS)
        naive_past = past.strftime("%Y-%m-%d %H:%M:%S")
        decay = temporal_decay(naive_past)
        assert abs(decay - 0.5) < 0.02

    def test_empty_string_returns_minimum(self):
        assert temporal_decay("") == 0.1

    def test_none_returns_minimum(self):
        assert temporal_decay(None) == 0.1

    def test_invalid_string_returns_minimum(self):
        assert temporal_decay("not-a-date") == 0.1

    def test_timezone_aware_timestamp(self):
        """Explicit UTC timezone in timestamp should work correctly."""
        now = datetime.now(timezone.utc)
        decay = temporal_decay(now.isoformat())
        assert decay > 0.99

    def test_future_timestamp_clamps_to_one(self):
        """A future timestamp should give decay = 1.0 (age clamped to 0)."""
        future = datetime.now(timezone.utc) + timedelta(days=1)
        decay = temporal_decay(future.isoformat())
        assert decay == 1.0


# ---------------------------------------------------------------------------
# composite_score tests
# ---------------------------------------------------------------------------

class TestCompositeScore:
    def test_perfect_scores(self):
        """Distance=0, importance=1, just accessed -> score ~1.0."""
        now = datetime.now(timezone.utc).isoformat()
        score = composite_score(0.0, 1.0, now)
        assert score > 0.99

    def test_far_distance_gives_low_score(self):
        """High distance = low relevance -> low score."""
        now = datetime.now(timezone.utc).isoformat()
        score = composite_score(0.9, 1.0, now)
        assert score < 0.15

    def test_old_memory_decays_score(self):
        """A memory from 60 days ago should have significantly lower score."""
        past = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
        recent = datetime.now(timezone.utc).isoformat()
        score_old = composite_score(0.3, 0.8, past)
        score_new = composite_score(0.3, 0.8, recent)
        assert score_old < score_new * 0.5


# ---------------------------------------------------------------------------
# C2: Search functions should NOT update last_accessed
# ---------------------------------------------------------------------------

class TestSearchDoesNotTouchLastAccessed:
    def _get_last_accessed(self, node_id: int) -> str:
        conn = get_connection()
        row = conn.execute("SELECT last_accessed FROM nodes WHERE id = ?", (node_id,)).fetchone()
        conn.close()
        return row["last_accessed"]

    def _set_last_accessed(self, node_id: int, timestamp: str):
        """Manually set last_accessed to a known value for testing."""
        conn = get_connection()
        conn.execute("UPDATE nodes SET last_accessed = ? WHERE id = ?", (timestamp, node_id))
        conn.commit()
        conn.close()

    def test_scored_search_all_does_not_update(self):
        """scored_search_all_episodes should NOT update last_accessed."""
        ep_id = insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="User likes Python",
            embedding=DUMMY_EMBEDDING,
        )

        old_time = "2020-01-01 00:00:00"
        self._set_last_accessed(ep_id, old_time)

        scored_search_all_episodes(DUMMY_EMBEDDING, top_k=5)

        after = self._get_last_accessed(ep_id)
        assert after == old_time, f"last_accessed was updated by search! Was {old_time}, now {after}"

    def test_scored_search_within_subtree_does_not_update(self):
        """scored_search_within_subtree should NOT update last_accessed."""
        ep_id = insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="User likes Java",
            embedding=DUMMY_EMBEDDING,
        )

        # Get the trace node ID (parent of episode)
        conn = get_connection()
        trace = conn.execute(
            "SELECT parent_id FROM nodes WHERE id = ?", (ep_id,)
        ).fetchone()
        conn.close()
        trace_id = trace["parent_id"]

        old_time = "2020-01-01 00:00:00"
        self._set_last_accessed(ep_id, old_time)

        scored_search_within_subtree(trace_id, DUMMY_EMBEDDING, top_k=5)

        after = self._get_last_accessed(ep_id)
        assert after == old_time, f"last_accessed was updated by subtree search! Was {old_time}, now {after}"

    def test_search_all_episodes_does_not_update(self):
        """search_all_episodes (database.py) should NOT update last_accessed."""
        ep_id = insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="User likes Rust",
            embedding=DUMMY_EMBEDDING,
        )

        old_time = "2020-01-01 00:00:00"
        self._set_last_accessed(ep_id, old_time)

        search_all_episodes(DUMMY_EMBEDDING, top_k=5)

        after = self._get_last_accessed(ep_id)
        assert after == old_time, f"last_accessed was updated by flat search! Was {old_time}, now {after}"

    def test_search_within_subtree_does_not_update(self):
        """search_within_subtree (database.py) should NOT update last_accessed."""
        ep_id = insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="User likes Go",
            embedding=DUMMY_EMBEDDING,
        )

        conn = get_connection()
        trace = conn.execute(
            "SELECT parent_id FROM nodes WHERE id = ?", (ep_id,)
        ).fetchone()
        conn.close()
        trace_id = trace["parent_id"]

        old_time = "2020-01-01 00:00:00"
        self._set_last_accessed(ep_id, old_time)

        search_within_subtree(trace_id, DUMMY_EMBEDDING, top_k=5)

        after = self._get_last_accessed(ep_id)
        assert after == old_time, f"last_accessed was updated by subtree search! Was {old_time}, now {after}"


# ---------------------------------------------------------------------------
# C2: touch_episodes should update last_accessed
# ---------------------------------------------------------------------------

class TestTouchEpisodes:
    def _get_last_accessed(self, node_id: int) -> str:
        conn = get_connection()
        row = conn.execute("SELECT last_accessed FROM nodes WHERE id = ?", (node_id,)).fetchone()
        conn.close()
        return row["last_accessed"]

    def _set_last_accessed(self, node_id: int, timestamp: str):
        conn = get_connection()
        conn.execute("UPDATE nodes SET last_accessed = ? WHERE id = ?", (timestamp, node_id))
        conn.commit()
        conn.close()

    def test_touch_updates_last_accessed(self):
        """touch_episodes should update last_accessed for specified IDs."""
        ep_id = insert_episode(
            domain_label="test",
            category_label="cat",
            trace_label="trace",
            content="User likes C++",
            embedding=DUMMY_EMBEDDING,
        )

        old_time = "2020-01-01 00:00:00"
        self._set_last_accessed(ep_id, old_time)

        touch_episodes([ep_id])

        after = self._get_last_accessed(ep_id)
        assert after != old_time, "touch_episodes did not update last_accessed"
        # CURRENT_TIMESTAMP is UTC, so compare against UTC now
        accessed_dt = datetime.fromisoformat(after).replace(tzinfo=timezone.utc)
        assert (datetime.now(timezone.utc) - accessed_dt).total_seconds() < 5

    def test_touch_only_affects_specified_ids(self):
        """touch_episodes should NOT update episodes that weren't specified."""
        ep1 = insert_episode(
            domain_label="test", category_label="cat", trace_label="t1",
            content="Fact 1", embedding=DUMMY_EMBEDDING,
        )
        ep2 = insert_episode(
            domain_label="test", category_label="cat", trace_label="t2",
            content="Fact 2", embedding=DUMMY_EMBEDDING,
        )

        old_time = "2020-01-01 00:00:00"
        self._set_last_accessed(ep1, old_time)
        self._set_last_accessed(ep2, old_time)

        # Only touch ep1
        touch_episodes([ep1])

        after1 = self._get_last_accessed(ep1)
        after2 = self._get_last_accessed(ep2)
        assert after1 != old_time, "ep1 should have been updated"
        assert after2 == old_time, "ep2 should NOT have been updated"

    def test_touch_empty_list_is_noop(self):
        """touch_episodes([]) should not crash or modify anything."""
        ep_id = insert_episode(
            domain_label="test", category_label="cat", trace_label="trace",
            content="Fact", embedding=DUMMY_EMBEDDING,
        )

        old_time = "2020-01-01 00:00:00"
        self._set_last_accessed(ep_id, old_time)

        touch_episodes([])

        after = self._get_last_accessed(ep_id)
        assert after == old_time

    def test_touch_multiple_episodes(self):
        """touch_episodes should update all specified episodes."""
        ids = []
        for i in range(5):
            ep_id = insert_episode(
                domain_label="test", category_label="cat", trace_label=f"t{i}",
                content=f"Fact {i}", embedding=DUMMY_EMBEDDING,
            )
            ids.append(ep_id)

        old_time = "2020-01-01 00:00:00"
        for eid in ids:
            conn = get_connection()
            conn.execute("UPDATE nodes SET last_accessed = ? WHERE id = ?", (old_time, eid))
            conn.commit()
            conn.close()

        touch_episodes(ids)

        for eid in ids:
            conn = get_connection()
            row = conn.execute("SELECT last_accessed FROM nodes WHERE id = ?", (eid,)).fetchone()
            conn.close()
            assert row["last_accessed"] != old_time, f"Episode {eid} was not updated"

    def test_touch_nonexistent_id_does_not_crash(self):
        """Touching a non-existent ID should not raise an error."""
        touch_episodes([99999])  # Should not crash


# ---------------------------------------------------------------------------
# Integration: search then touch flow
# ---------------------------------------------------------------------------

class TestSearchThenTouchFlow:
    def _get_last_accessed(self, node_id: int) -> str:
        conn = get_connection()
        row = conn.execute("SELECT last_accessed FROM nodes WHERE id = ?", (node_id,)).fetchone()
        conn.close()
        return row["last_accessed"]

    def _set_last_accessed(self, node_id: int, timestamp: str):
        conn = get_connection()
        conn.execute("UPDATE nodes SET last_accessed = ? WHERE id = ?", (timestamp, node_id))
        conn.commit()
        conn.close()

    def test_search_does_not_touch_but_explicit_touch_does(self):
        """Full flow: search returns results without touching, then touch_episodes updates."""
        ep_id = insert_episode(
            domain_label="test", category_label="cat", trace_label="trace",
            content="User's favorite color is blue", embedding=DUMMY_EMBEDDING,
        )

        old_time = "2020-01-01 00:00:00"
        self._set_last_accessed(ep_id, old_time)

        # Search — should NOT update
        results = scored_search_all_episodes(DUMMY_EMBEDDING, top_k=5)
        assert self._get_last_accessed(ep_id) == old_time

        # Now explicitly touch — should update
        result_ids = [r["id"] for r in results]
        touch_episodes(result_ids)
        assert self._get_last_accessed(ep_id) != old_time

    def test_decay_meaningful_after_search_without_touch(self):
        """Without touch, old memories should properly decay over time."""
        ep_id = insert_episode(
            domain_label="test", category_label="cat", trace_label="trace",
            content="User was born in 2004", embedding=DUMMY_EMBEDDING,
        )

        # Set to 60 days ago
        old_time = (datetime.now(timezone.utc) - timedelta(days=60)).strftime("%Y-%m-%d %H:%M:%S")
        self._set_last_accessed(ep_id, old_time)

        # Search should NOT refresh the timestamp
        scored_search_all_episodes(DUMMY_EMBEDDING, top_k=5)

        # Verify it's still old
        assert self._get_last_accessed(ep_id) == old_time

        # Verify the decay is significant (60 days = 2 half-lives = ~0.25)
        decay = temporal_decay(old_time)
        assert decay < 0.3
