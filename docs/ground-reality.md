This document describes LIHME v1 (removed in v2).

# Ground Reality: LIHME Codebase Assessment

**Written:** 2026-03-20 — based on direct code inspection of all key backend files and frontend components.

This is an honest, evidence-based audit. Not marketing. Not what we wish were true.

---

## What Actually Works Well

### 1. Retrieval Routing — the core thing that matters
The direct L2 distance ranking (`rank_nodes_by_distance` in `database.py:~500`) is the single best decision in the codebase. It replaced a sqlite-vec k-filter that was returning wrong results. The current approach fetches all nodes at a level and ranks them exactly. For small node sets (domains, categories, traces) this is fast and correct. 10/10 accuracy on the test set is real.

### 2. Wide-Beam Retry Chain
`_select_beam_nodes()` in `tools.py:~70` picks the top `beam_width` nodes within a `margin=0.25` distance band of the best match. If the narrow beam scores below `LOW_SCORE_THRESHOLD=0.15`, it automatically retries with `WIDE_BEAM_WIDTH=5`. If that also fails, it falls through to `_keyword_search_episodes()`. This three-tier fallback is solid and covers the common case of abbreviations/technical terms that vector similarity alone misses.

### 3. Extraction Queue Serialization
Background extraction runs through a single `asyncio.Queue` in `main.py:80-110`. Only one extraction job runs at a time. This prevents the race condition where two conversations could insert conflicting episodes simultaneously. The queue also buffers cleanly — requests don't block waiting for extraction.

### 4. `touch_episodes()` — selective last_accessed updates
Only memories that the LLM actually used in its reply get their `last_accessed` timestamp updated. The mechanism is: `_last_retrieved_ids` global buffer in `tools.py`, consumed by `get_and_clear_retrieved_ids()` in `main.py:166-168`. This is correct behaviour — browsing memories during routing doesn't count as using them.

### 5. Normalized Embeddings
`normalize_vector()` in `embeddings.py` ensures all vectors have unit norm before storage. `_serialize_vector()` normalizes as a safety net even if the caller forgets. This makes L2 distance equivalent to cosine distance, which is the right choice for semantic similarity. nomic-embed-text already returns normalized vectors, so the normalization is a no-op in practice but protects against future embedding model changes.

### 6. Canonical Metadata System
Each episode stores structured `entity/attribute/value/single_valued` metadata. The `single_valued` flag prevents conflicting facts (e.g., two different GPAs) from coexisting. The `backfill_episode_metadata()` migration runs safely on startup without touching node_vectors. The CGPA regex fix and entity-to-attribute fallback in `canonical.py` are correct.

### 7. Composite Scoring for Pruning
`composite_score = relevance × importance × temporal_decay` in `pruner.py:~80` is a good model. The exponential decay with a 30-day half-life is appropriately tuned for personal facts (things don't go stale that fast). `merge_similar_siblings()` with cosine threshold 0.95 correctly collapses near-duplicate episodes.

### 8. Tracer + Frontend Visualization
The `/trace` endpoint and `TracePanel.tsx` are genuinely useful for debugging retrieval. The step-by-step playback (1200ms interval, prev/next/play/pause) with progressive tree highlighting is well-implemented. The `ACTION_LABELS` and `ACTION_COLORS` maps in the frontend cleanly separate display logic from routing logic. The tree layout algorithm (recursive `leaf_count` + center-over-subtree positioning) produces a correct hierarchical layout.

### 9. Test Infrastructure
119 tests (100 unit + 19 E2E) across 5 files with proper isolation via `isolated_db` fixture in conftest.py. The E2E tests correctly skip when the server is down rather than failing. The fix for the pruner-wipeout incident (save/restore timestamps in finally block) shows mature test discipline.

### 10. Memory Gate Rule-Based Fast Path
`classify_memory_worthiness()` in `gate.py` has a rule-based path that handles stable personal facts (name, CGPA, year, degree) without hitting the LLM. This is fast and reliable for high-confidence cases.

---

## Known Failures and Weaknesses

### CRITICAL: sqlite-vec Virtual Table is Fragile
`update_node_representation()` in `database.py` does a DELETE+INSERT on `node_vectors`. This is necessary (sqlite-vec has no UPDATE) but it's the direct cause of 3 database wipeouts. If this function is called in a loop or during an exception path, the virtual table silently corrupts. There is no transaction-level protection around these operations. **One wrong call here can wipe the entire memory store.**

Mitigation in place: `normalize_all_embeddings()` was removed from startup. But the underlying fragility remains.

### HIGH: Score Propagation Weights are Magic Numbers
In `tools.py`, the routing scores are hardcoded:
- Domain: `0.9 * vec_score + 0.1 * lex_score`
- Category: `0.55 * parent + 0.35 * vec + 0.10 * lex`
- Trace: `0.45 * parent + 0.40 * vec + 0.15 * lex`
- Episode: `0.65 * composite + 0.35 * parent`

These numbers were set by intuition, not measurement. There is no benchmark to tell if they're optimal or if changing them improves recall. The values are spread across the function body, not defined as named constants at the top. If weights are wrong, retrieval silently degrades.

### HIGH: No Query Expansion for Abbreviations
If a user asks "what is my CGPA", the query "CGPA" gets embedded as-is. The embedding for "CGPA" is semantically distant from "grade point average" in the vector space. There is a keyword fallback, but that only fires *after* the vector search fails — it's a rescue mechanism, not prevention. Common abbreviations (CGPA, GPA, DOB, HW, bday, uni) will miss on the primary vector search path every time.

### HIGH: `_simple_singularize()` is Naive
`pruner.py:~200`: the singularization rules are `ies→y`, `ses→s`, `s→empty`. This misses irregular plurals: "children" stays "children", "people" stays "people", "feet" stays "feet". It also over-fires: "class" becomes "clas", "address" becomes "addres". Result: duplicate nodes like `["hobby", "hobbies"]` or `["skill", "skills"]` won't be merged by `normalize_labels()`, causing fragmentation in the tree.

### HIGH: `_parse_with_retry()` Greedy Regex Can Fail Silently
`extractor.py:~150`: the fallback regex is `r"\[[\s\S]*\]"`. If the LLM outputs `[...]\n\nHere's some explanation [with brackets]`, the regex matches from the first `[` to the last `]`, potentially including garbage. The "simpler prompt retry" as the next fallback burns an extra LLM call. If all three attempts fail, extraction silently returns NOOP — the conversation's facts are lost with no user-visible signal.

### MEDIUM: Internal Node Summaries are Concatenation, Not Semantic
`_summarize_node_from_children()` in `database.py:~350` is NOT an LLM summary. It's: take up to 15 child content snippets (first 250 chars each), join with `; `, truncate to 2000 chars. The embedding of this concatenation is used for domain/category/trace routing. For nodes with heterogeneous children, this concatenation dilutes the embedding — the parent ends up in a semantic "average" that matches nothing well. This is a known architectural limitation but it's worth naming: routing quality degrades as category nodes grow more diverse.

### MEDIUM: Memory Gate LLM Path Sometimes Rejects Valid Updates
The LLM-based gate path in `gate.py` has been observed rejecting CGPA updates (treating a new value as "not memory-worthy" because it looks like a question, not a statement). The rule-based path catches the most common cases, but the LLM path is unpredictable for edge cases. When the gate incorrectly rejects, there is no feedback to the user and no retry.

### MEDIUM: Beam Width is Hardcoded, Not Proportional
`DEFAULT_BEAM_WIDTH=2` is fixed regardless of how many nodes exist at a level. With 2 domains it's fine. With 20 domains it means 18 are never considered. `_select_beam_nodes()` uses `margin=0.25` to widen the beam, but only among nodes within distance band of the best — it doesn't scale with node count. A domain that's 0.30 distance from best gets cut even if it contains the right answer.

### MEDIUM: Category Nodes Can Grow Unbounded
There is no mechanism to split a category node when it has too many children. If the "Technology" category accumulates 50 trace nodes, routing through it becomes a flat search over all 50. The `search_within_subtree()` function uses sqlite-vec k-filter (not L2 ranking), so it's subject to the same accuracy issues that motivated switching to direct ranking in the first place. Phase 10 addresses this but it hasn't been built yet.

### MEDIUM: Session History is In-Memory Only
`_sessions: dict[str, list]` in `main.py:74`. Restart the server and all conversation history is gone. The LLM has no context from prior turns in a new session. For a "personal memory" tool, losing the active conversation context on restart is a real usability issue. (Long-term facts are stored in the DB and retrieved via search_memory — but the immediate conversation window is lost.)

### LOW: `/tree` Endpoint Has Quadratic `leaf_count`
In `main.py:259-263`, the `leaf_count()` function recursively sums children. It's called inside `position_subtree()`, which also recurses. For a tree with N nodes, this is O(N²) in the worst case. With 62 episodes and maybe 165 total nodes it's fine. At a few thousand nodes it will noticeably slow `/tree` responses.

### LOW: Frontend React Key Uses Array Index
`TracePanel.tsx:267` — `key={step.step}` uses step index, which is fine in this specific case since steps are read-only. But in the chat panel, messages likely use array index as key (FRONT-01 in requirements), causing React reconciliation issues when messages are inserted or reordered.

### LOW: No Error Boundaries in Frontend
A crash in the tree visualization (e.g., malformed node data from `/tree`) will unmount the entire React app. There are no error boundaries around `TreeView` or the chat panel. The user sees a blank screen with a console error instead of an isolated failure.

### LOW: Icon-Only Buttons Lack aria-label
The playback controls (Prev, Next, Play, Pause, Reset) in TracePanel are text, so they're accessible. But the tree zoom/fit controls in the main view are likely icon-only without aria-labels (FRONT-05).

---

## Neutral / Worth Knowing

**The maintenance worker runs every 10 minutes regardless of activity.** On an idle machine this is harmless. If someone runs the server overnight with rapid data entry, they might see unexpected pruning on low-importance episodes. `MIN_SCORE_THRESHOLD=0.05` is the safety floor — anything above that survives.

**`rebuild_internal_nodes()` on startup takes ~45 seconds.** This re-embeds all domain/category/trace labels using nomic-embed-text. It runs every restart because internal node embeddings are not persisted. For 165 nodes with a CPU-only setup this is acceptable, but it means the server is not immediately ready after start.

**The backup at `data/memory-backup-20260309-073120.db` is the ground truth for production data.** 8 domains, 62 episodes. If anything corrupts the main DB, restore from there. Don't let this file get deleted.

**`_keyword_search_episodes()` stop word list is hardcoded** in tools.py: `{"what", "is", "my", "the", "a", "an", "of", "in", ...}`. If someone asks "who is my family doctor named", all useful tokens pass through. This is fine. But the list is not exported or tested directly.

---

## Summary Table

| Area | Status | Confidence |
|------|--------|------------|
| Core retrieval accuracy | Working well | High |
| Beam retry + keyword fallback | Working well | High |
| Extraction serialization | Working well | High |
| touch_episodes correctness | Working well | High |
| Normalized embeddings | Working well | High |
| Canonical metadata | Working well | High |
| Score weights | Magic numbers, unvalidated | High |
| Query expansion | Missing entirely | High |
| Singularization | Broken for irregulars | High |
| JSON extraction robustness | Fragile on LLM formatting variations | Medium |
| sqlite-vec fragility | Known risk, mitigation in place | High |
| Internal node summaries | Concatenation not semantic, degrades at scale | Medium |
| Memory gate accuracy | Mostly good, occasional false rejects | Medium |
| Adaptive beam width | Hardcoded, won't scale | High |
| Category depth limit | Not implemented yet | High |
| Session persistence | Lost on restart | Medium |
| Tree layout performance | Fine now, O(N²) at scale | Low |
| Frontend stability | No error boundaries | Low |
| Frontend accessibility | Missing aria-labels on some controls | Low |

---

*This document reflects code state as of 2026-03-20. It is not a TODO list — see ISSUES_AND_FIXES.md and REQUIREMENTS.md for that. This is a factual record of what was built, what works, and what doesn't.*
