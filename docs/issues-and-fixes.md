This document describes LIHME v1 (removed in v2).

# LIHME - Issues & Fix Plan

## Phase 1 - COMPLETED

**Changes made:**
- `database.py`: Richer summaries (15 children, 250 chars, 2000 total), `rank_nodes_by_distance()` for exact L2 distance, no more sqlite-vec k-filter problem
- `tools.py`: Direct distance ranking, wide-beam retry (beam=5, margin=0.25) when low confidence, keyword fallback for abbreviations, `_route_through_domains()` shared logic
- `tracer.py`: Same wide-beam retry + keyword fallback, `wide_beam_retry` and `keyword_fallback` steps
- `seed_test_data.py`: `rebuild_internal_nodes()` after seeding
- `TracePanel.tsx`: Added `wide_beam_retry` and `keyword_fallback` action labels/colors
- Tokenizer minimum lowered from 3 to 2 chars (catches "f1", "ai", etc.)
- **Result: 10/10 end-to-end accuracy** (was ~3/10)

---

## Remaining Issues

### C1: Internal Node Embeddings Are Too Weak (PARTIALLY FIXED)

**Problem**: Domain/category/trace nodes are embedded from single-word labels like `"education"` or `"preferences"`. These vectors have poor semantic overlap with real queries like "what's my CGPA?" or "what games do I play?", causing wrong domain selection or flat fallback.

**Root Cause**: `extractor.py` embeds `domain.replace("_", " ")` which gives single-word embeddings. `refresh_internal_node()` in `database.py` concatenates child snippets but doesn't generate a real semantic summary.

**Files**: `backend/app/memory/extractor.py` (lines 407-409), `backend/app/memory/database.py` (`refresh_internal_node`, `_summarize_node_from_children`)

**Fix**: After inserting episodes, generate LLM summaries for each internal node based on its children. Embed the summary, not the label. Example: domain "education" becomes `"User's educational background including Northbridge University, 4th year CSE, CGPA 8.7, cloud computing course, and AWS certification"`.

**Impact**: Fixes most routing failures. Single biggest improvement possible.

---

### C2: `last_accessed` Updated on Search, Not on Use

**Problem**: Every `search_within_subtree()` and `search_all_episodes()` call updates `last_accessed` for ALL returned episodes, even if the agent never mentions them in the reply. This inflates temporal decay scores and prevents old unused memories from being pruned.

**Files**: `backend/app/memory/database.py` (`search_within_subtree`, `search_all_episodes`)

**Fix**: Remove the `last_accessed` update from search functions. Instead, update it in `graph.py` after the agent generates a reply, only for memories that were actually included in the response.

**Impact**: Temporal decay becomes meaningful. Old unused memories will properly decay and get pruned.

---

### C3: Cosine vs L2 Distance Mismatch

**Problem**: sqlite-vec uses L2 (Euclidean) distance, but SSDP merge computes cosine similarity manually. Thresholds are calibrated for different metrics:
- `MAX_DOMAIN_DISTANCE = 1.15` (L2)
- `MERGE_SIMILARITY_THRESHOLD = 0.95` (cosine)
- `RUNNER_UP_MARGIN = 0.1` (L2)

For normalized vectors: `L2^2 = 2 - 2*cosine`. If nomic-embed-text doesn't normalize, thresholds behave inconsistently.

**Files**: `backend/app/agent/tools.py`, `backend/app/memory/pruner.py`

**Fix**: Normalize all embeddings to unit vectors before storing. Then L2 and cosine are directly related and thresholds are consistent. Add a `_normalize(vec)` helper in `embeddings.py`.

**Impact**: Consistent distance metrics across routing and maintenance.

---

### C4: Seed Script Doesn't Refresh Ancestor Chain

**Problem**: `seed_test_data.py` inserts episodes with label embeddings for internal nodes but never calls `refresh_ancestor_chain()`. So after seeding, domain/category/trace nodes have raw label embeddings, not child-aware summaries.

**Files**: `backend/seed_test_data.py`

**Fix**: After all episodes are inserted, loop through all episode IDs and call `refresh_ancestor_chain()` for each (or deduplicate by walking up once per branch).

**Impact**: Testing with seeded data actually uses proper internal node embeddings.

---

## High Issues

### H1: Fixed 4-Level Tree Depth

**Problem**: Tree is always Domain -> Category -> Trace -> Episode. With many facts in one domain (e.g., 50 preferences), you get a wide, shallow tree with dozens of categories. MemTree handles this with adaptive depth.

**Files**: `backend/app/memory/database.py` (schema), `backend/app/memory/extractor.py` (classification)

**Fix (future)**: Allow splitting a category into sub-categories when child count exceeds a threshold (e.g., 10+ traces). This is a larger architectural change.

**Impact**: Better scaling for users with lots of memories in one domain.

---

### H2: No Query Expansion or Rewriting

**Problem**: Query "CGPA" won't match embedding for "grade point average". Query "F1 team" won't match "motorsport preferences". The system relies entirely on raw query embedding matching node embeddings.

**Files**: `backend/app/agent/tools.py` (search_memory)

**Fix**: Before embedding the query, use the LLM to expand it with synonyms and related terms. Example: "CGPA" -> "CGPA cumulative grade point average academic performance GPA". Or add a lightweight keyword-to-domain mapping.

**Impact**: Significantly better routing for queries using abbreviations or informal language.

---

### H3: Score Propagation Weights Are Magic Numbers

**Problem**: Weights at each level are hardcoded with no principled basis:
- Domain: `0.9 * vector + 0.1 * lexical`
- Category: `0.55 * parent + 0.35 * vector + 0.10 * lexical`
- Trace: `0.45 * parent + 0.40 * vector + 0.15 * lexical`
- Episode: `0.65 * composite + 0.35 * parent`

**Files**: `backend/app/agent/tools.py`

**Fix**: Make weights configurable (constants at top of file). Optionally, run a small eval set (20-30 query/expected-answer pairs) to tune them empirically.

**Impact**: Easier to tune routing accuracy without code changes.

---

### H4: Temporal Decay Uses Naive Datetime

**Problem**: `datetime.now()` returns naive (no timezone) datetime. Database uses `CURRENT_TIMESTAMP` (also naive). Breaks if server restarts in different timezone or DST changes.

**Files**: `backend/app/memory/pruner.py` (line 49)

**Fix**: Use `datetime.now(timezone.utc)` everywhere. Ensure DB timestamps are stored as UTC. Add migration to convert existing timestamps.

**Impact**: Prevents decay calculation bugs across timezone/DST changes.

---

## Medium Issues

### M1: Naive Label Singularization

**Problem**: Only handles common suffixes (`ies->y`, `ses->s`, `s->(empty)`). Misses irregular plurals: children, people, feet, etc.

**Files**: `backend/app/memory/pruner.py` (`_singularize`)

**Fix**: Use a proper lemmatizer (e.g., `inflect` library) or expand the suffix rules to cover more cases.

**Impact**: Prevents duplicate nodes for irregular plural labels.

---

### M2: JSON Extraction Fragility

**Problem**: qwen2.5:7b sometimes produces malformed JSON. Current fallback chain: strict parse -> regex match -> retry with simpler prompt. The regex `r"\[[\s\S]*\]"` is greedy and can match incorrectly if output contains multiple arrays.

**Files**: `backend/app/memory/extractor.py`

**Fix**: Use a more robust JSON parser (e.g., `json-repair` library). Or switch to structured/constrained output if Ollama supports it for this model.

**Impact**: Fewer extraction failures.

---

### M3: No Deduplication at Node Creation (Case Sensitivity)

**Problem**: `insert_episode()` does `find_node(LAYER_DOMAIN, domain_label)` with raw label. If extraction produces "Relationships" once and "relationships" another time, two domain nodes are created.

**Files**: `backend/app/memory/database.py` (`insert_episode`, `find_node`)

**Fix**: Normalize label (lowercase, strip) before `find_node` call. The `normalize_label()` function exists in `canonical.py` but isn't used at node lookup time.

**Impact**: Prevents duplicate hierarchy nodes from case differences.

---

### M4: Beam Width Not Adaptive

**Problem**: `DEFAULT_BEAM_WIDTH = 2` is hardcoded. For a tree with 3 domains it's fine, but with 20 domains, beam=2 may miss the correct one. Conversely, with 2 domains, beam=2 means searching both every time.

**Files**: `backend/app/agent/tools.py`

**Fix**: Make beam width proportional to node count at each level, e.g., `min(ceil(count * 0.3), 5)`. Or use distance-gap heuristic (include all nodes within 0.15 of best).

**Impact**: Better routing accuracy as tree grows.

---

### M5: Ancestor Embeddings Use Concatenation, Not Summaries

**Problem**: `_summarize_node_from_children()` returns `f"{label}: {snippets}"` where snippets are first 50 chars of each child. This is not a semantic summary — just concatenated text.

**Files**: `backend/app/memory/database.py` (`_summarize_node_from_children`, `refresh_internal_node`)

**Fix**: Use LLM to generate a 1-sentence summary from children. Cache the summary in the `summary` column. Only regenerate when children change.

**Impact**: Directly tied to C1. Better internal node embeddings = better routing.

---

## Low Issues

### L1: React Key Anti-Pattern

**Problem**: Chat messages use array index as React key. Can cause rendering bugs if messages are reordered or filtered.

**Files**: `frontend/src/App.tsx`

**Fix**: Add a unique `id` field to each message (e.g., `crypto.randomUUID()`).

---

### L2: No Error Boundaries in Frontend

**Problem**: A crash in TreeView or TracePanel takes down the entire app.

**Files**: `frontend/src/App.tsx`

**Fix**: Add React error boundary components around TreeView and the chat panel.

---

### L3: Unsafe Type Casting in HMemNode

**Problem**: `data as unknown as HMemNodeData` bypasses TypeScript safety.

**Files**: `frontend/src/components/HMemNode.tsx`

**Fix**: Use proper generic typing with `NodeProps<HMemNodeData>`.

---

### L4: No Debouncing on Trace Queries

**Problem**: User can spam the trace button, triggering multiple concurrent requests.

**Files**: `frontend/src/components/TracePanel.tsx`

**Fix**: Disable the button while loading (already partially done), add debounce on input.

---

### L5: No ARIA Labels on Buttons

**Problem**: Buttons like play/pause/refresh lack accessibility labels.

**Files**: `frontend/src/components/TracePanel.tsx`, `frontend/src/components/TreeView.tsx`

**Fix**: Add `aria-label` attributes to all icon-only buttons.

---

## Execution Order

| Phase | Issues | Effort | Rationale |
|-------|--------|--------|-----------|
| ~~1~~ | ~~C1 + M5 + C4~~ | ~~High~~ | ~~DONE: Rich summaries, direct distance, wide-beam retry, keyword fallback, seed rebuild~~ |
| 2 | M3 | Low | Case normalize at node lookup — prevent structural duplication early. |
| 3 | C2 + H4 | Medium | Fix temporal decay: UTC timestamps + only update on actual use. |
| 4 | C3 | Medium | Normalize embeddings, make L2/cosine consistent. |
| 5 | Metadata validation | Medium | NEW: Verify canonical identities are consistent, collapse duplicates. |
| 6 | H2 (lightweight) | Medium | Static synonym/abbreviation map for query expansion. No LLM. |
| 7 | H3 + M4 + eval set | Medium | Build 25-query benchmark FIRST, then tune weights and beam width. |
| 8 | M1 + M2 | Low | Better singularization, JSON parsing polish. |
| 9 | L1-L5 | Low | Frontend polish: keys, error boundaries, types, a11y. |
| 10 | H1 | High | Adaptive tree depth (larger architectural change, do last). |
