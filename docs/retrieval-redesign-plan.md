This document describes LIHME v1 (removed in v2).

# LIHME Retrieval and Variable-Depth Memory Redesign Plan

## 1. Objective

This document defines a detailed implementation plan for improving the LIHME memory system in three areas:

1. Fix memory retrieval accuracy
2. Support variable-depth memory trees
3. Improve how new memories are inserted into the tree

The main problem today is not that the tree exists. The problem is that retrieval is too brittle because traversal is based on short branch labels and hard routing. The current design organizes memory, but it does not yet retrieve memory robustly enough.

The plan below is designed to preserve the tree-based nature of the system rather than replacing it with standard flat RAG.

---

## 2. Current System Summary

## 2.1 Current Tree Shape

The current backend assumes a fixed hierarchy:

- `domain`
- `category`
- `trace`
- `episode`

This is hardcoded in the schema and retrieval logic.

Relevant files:

- [database.py](../backend/app/memory/database.py)
- [tools.py](../backend/app/agent/tools.py)
- [tracer.py](../backend/app/memory/tracer.py)

## 2.2 Current Insertion Behavior

The extractor asks the LLM to output:

- `domain`
- `category`
- `trace`
- `fact`
- `importance`

Then the system inserts the memory into that exact fixed path.

## 2.3 Current Retrieval Behavior

Retrieval currently works like this:

1. Embed query
2. Match query against domain nodes
3. Pick best domain
4. Match query against categories inside that domain
5. Pick best category
6. Match query against traces inside that category
7. Pick best trace
8. Retrieve episodes from that trace

This is tree traversal, but it is greedy and fragile.

---

## 3. Main Problems

## 3.1 Hard Routing Causes Wrong Answers

If the wrong domain or category is chosen early, the correct subtree is never explored.

Example:

- Query: "what is my cgpa?"
- If the system routes to the wrong branch because label embeddings are noisy, the right memory becomes unreachable

## 3.2 Internal Nodes Are Not Semantic Enough

Most internal nodes are represented by labels such as:

- `education`
- `family`
- `mother`
- `university`

These are too short and too abstract to reliably represent the actual facts below them.

A branch should represent subtree meaning, not just its name.

## 3.3 The Tree Is Fixed to Depth 4

The current schema prevents structures like:

- `education -> university -> northbridge_university -> academics -> cgpa`
- `education -> school -> st_xaviers -> profile -> graduation_year`
- `work -> internship -> infosys -> stack -> spring_boot`

This reduces expressiveness and makes some memory organization unnatural.

## 3.4 The LLM Would Drift If Allowed To Freely Invent Paths

If the LLM is simply told to create arbitrary paths, it will likely produce inconsistent trees:

- `education -> university -> cgpa`
- `education -> academics -> grades -> cgpa`
- `schooling -> college -> academic_record`

All of these may represent the same idea. This would hurt retrieval and maintenance badly.

## 3.5 Retrieval Logic Is Incomplete In Some Places

There are placeholder areas in the code where retrieval scoring is not fully implemented cleanly. This creates correctness and debugging problems even before any larger redesign.

---

## 4. Design Goals

The redesign should satisfy the following goals.

## 4.1 Retrieval Goals

- Keep retrieval tree-based
- Avoid one wrong branch killing recall
- Make internal nodes semantically meaningful
- Preserve efficiency better than full flat retrieval across all memory leaves

## 4.2 Structure Goals

- Support variable-depth trees
- Allow shallow paths for simple memories
- Allow deep paths for entity-heavy or attribute-heavy memories
- Avoid uncontrolled schema drift

## 4.3 Insertion Goals

- Let the LLM propose structure
- Let the backend resolve final placement
- Reuse existing nodes where possible
- Keep tree growth consistent over time

## 4.4 Maintenance Goals

- Avoid duplicate branches
- Avoid synonym drift
- Avoid over-aggressive merging of unrelated entities
- Keep the tree explainable

---

## 5. Recommended Strategy

The recommended strategy is:

1. Stabilize retrieval on the current fixed tree
2. Add semantic summaries to internal nodes
3. Replace greedy routing with beam traversal
4. Improve extractor output into structured insertion hints
5. Then migrate to a generic variable-depth tree

This is safer than doing a full variable-depth redesign immediately.

---

## 6. Phase 1: Retrieval Stabilization On Current Schema

## 6.1 Goal

Improve retrieval accuracy while still using the current fixed structure:

- `domain -> category -> trace -> episode`

## 6.2 Changes

### 6.2.1 Add Semantic Summaries To Internal Nodes

Each non-leaf node should contain:

- `label`
- `summary`
- `summary_embedding`

Current problem:

- branch routing uses label embeddings only

Target:

- branch routing uses subtree summary meaning

Example:

Current node:

- label: `mother`

Better node:

- label: `mother`
- summary: `Facts about the user's mother, including profession, family role, and related details.`

Better still:

- summary generated from actual children:
  - `The user's mother is a school teacher who teaches mathematics. Additional family details related to the user's mother are stored here.`

### 6.2.2 Update Ancestor Summaries Bottom-Up

Whenever a new episode is inserted:

1. insert leaf episode
2. collect its ancestors
3. regenerate or incrementally update ancestor summaries
4. regenerate summary embeddings for those ancestors

This makes internal nodes reflect the subtree content over time.

### 6.2.3 Replace Greedy Traversal With Beam Traversal

Current behavior:

- one best domain
- one best category
- one best trace

Target behavior:

- keep top `b` branches at each level

Recommended initial beam widths:

- domain beam width: `2`
- category beam width: `2`
- trace beam width: `2`

This still preserves traversal, but avoids catastrophic early mistakes.

### 6.2.4 Add Branch Scoring Formula

Branch score should combine:

- semantic similarity between query and branch summary embedding
- optional label overlap bonus
- optional entity overlap bonus
- optional prior branch score carryover

Suggested formula:

```text
branch_score(child) =
  0.70 * sim(query, child.summary_embedding)
+ 0.15 * sim(query, child.label_embedding)
+ 0.10 * lexical_overlap(query_tokens, child.label_tokens)
+ 0.05 * parent_branch_score
```

This can be tuned later.

### 6.2.5 Improve Episode Ranking

Final episodes retrieved from surviving branches should be ranked using:

- leaf semantic similarity
- importance
- recency
- branch relevance

Suggested formula:

```text
episode_score =
  0.60 * sim(query, episode_embedding)
+ 0.15 * branch_score
+ 0.15 * importance
+ 0.10 * recency_decay
```

### 6.2.6 Fix Incomplete Retrieval Paths

The current code has some incomplete or placeholder retrieval logic. This should be cleaned first before judging the architecture.

### 6.2.7 Add Retrieval Trace Diagnostics

The trace output should show:

- candidate branches at each level
- selected branches
- scores
- pruned alternatives
- final episodes
- route explanation

This will be critical for debugging.

## 6.3 Files Affected

- [backend/app/memory/database.py](../backend/app/memory/database.py)
- [backend/app/agent/tools.py](../backend/app/agent/tools.py)
- [backend/app/memory/tracer.py](../backend/app/memory/tracer.py)
- [backend/app/memory/extractor.py](../backend/app/memory/extractor.py)

## 6.4 Expected Output Of Phase 1

- wrong-domain routing decreases significantly
- retrieval remains tree-based
- trace becomes explainable
- internal nodes become useful semantic guides instead of just taxonomy labels

## 6.5 Estimated Effort

- 2 to 4 days

---

## 7. Phase 2: Improve Memory Insertion Without Variable Depth Yet

## 7.1 Goal

Keep the current schema temporarily, but make insertion more structured and less LLM-fragile.

## 7.2 New Extractor Output Model

Instead of returning only:

- `domain`
- `category`
- `trace`

the LLM should return:

- `fact`
- `importance`
- `domain`
- `category`
- `trace`
- `entity` optional
- `attribute` optional
- `path_candidates` optional

Example:

```json
{
  "operation": "ADD",
  "fact": "The user's CGPA is 8.7 out of 10 at Northbridge University.",
  "importance": 0.8,
  "domain": "education",
  "category": "university",
  "trace": "academics",
  "entity": "northbridge_university",
  "attribute": "cgpa",
  "path_candidates": [
    ["education", "university", "academics", "cgpa"],
    ["education", "academics", "cgpa"]
  ]
}
```

## 7.3 Backend Path Resolution

The LLM should not be the final authority on tree placement.

The backend should:

1. normalize labels
2. inspect existing sibling nodes
3. compare candidate labels against existing nodes
4. reuse matching nodes if similarity is above threshold
5. create new node only if no existing node is a good match

This avoids schema drift.

## 7.4 Controlled Reuse Rules

When inserting:

- prefer exact label match
- else prefer semantic match above threshold
- else create new node
- do not create synonym variants if a close match exists

Example:

If `university` already exists, do not create:

- `college`
- `higher_education`
- `institution`

unless the meaning is truly different.

## 7.5 Improve Duplicate Detection

Current duplicate detection is too flat.

Target duplicate policy:

- first search likely matching subtree
- then search semantically similar leaves
- compare entity and attribute if present
- if exact semantic duplicate, skip
- if old fact is replaced, update rather than append

## 7.6 Expected Output Of Phase 2

- cleaner branch reuse
- fewer duplicate branches
- more stable insertion behavior
- easier migration to variable depth later

## 7.7 Estimated Effort

- 1 to 2 days

---

## 8. Phase 3: Variable-Depth Tree Redesign

## 8.1 Goal

Replace fixed four-level hierarchy with a generic semantic tree that supports paths of varying depth.

## 8.2 Key Principle

The LLM should not freely invent arbitrary final paths.

Instead:

- the LLM proposes candidate structure
- the backend resolves final structure

This is necessary to keep the tree consistent over time.

---

## 9. Target Variable-Depth Tree Model

## 9.1 New Generic Node Types

Instead of fixed `layer`, use flexible `node_type`.

Suggested values:

- `root`
- `domain`
- `collection`
- `entity`
- `aspect`
- `attribute`
- `memory`

Not every path uses every type.

## 9.2 Suggested Schema

Suggested node fields:

- `id`
- `parent_id`
- `node_type`
- `label`
- `summary`
- `importance`
- `depth`
- `metadata_json`
- `created_at`
- `last_accessed`

Vector table:

- `node_id`
- `embedding`

Optional:

- distinguish `summary_embedding` from `label_embedding`
- or store only one main routing embedding built from summary content

## 9.3 Example Paths

### Education

- `education -> university -> northbridge_university -> academics -> cgpa -> memory`
- `education -> university -> northbridge_university -> profile -> name -> memory`
- `education -> school -> st_xaviers -> academics -> graduation_year -> memory`

### Work

- `work -> internship -> infosys -> role -> backend_developer -> memory`
- `work -> internship -> infosys -> tech_stack -> spring_boot -> memory`

### Health

- `health -> condition -> eyesight -> details -> prescription -> memory`

### Identity

- `identity -> personal -> core -> birth_date -> memory`

### Preferences

- `preferences -> music -> favorite_artist -> ap_dhillon -> memory`

---

## 10. Controlled Insertion Grammar

## 10.1 Purpose

The grammar constrains tree growth so it stays semantically useful.

## 10.2 Recommended Path Pattern

General pattern:

- `domain`
- `subdomain_or_collection`
- `entity`
- `aspect`
- `attribute`
- `memory`

This is not mandatory for every fact. It is a preferred pattern.

## 10.3 Rules

### Rule 1: Use The Shortest Meaningful Path

Do not create unnecessary levels.

Bad:

- `education -> educational_life -> university_studies -> academic_information -> grade_metrics -> cgpa`

Good:

- `education -> university -> academics -> cgpa`

### Rule 2: Create Entity Nodes For Stable Objects

Use entity nodes for things like:

- person
- institution
- company
- project
- pet
- city
- school
- university

Examples:

- `northbridge_university`
- `infosys`
- `mother`
- `bruno`
- `lihime_project`

### Rule 3: Create Attribute Nodes Only If They Help Group Multiple Facts

Good:

- `mother -> personal_details -> profession`
- `mother -> personal_details -> age`

Not necessary if only a single fact exists and no expansion is likely.

### Rule 4: Reuse Existing Path Segments

If `education -> university -> northbridge_university` already exists, new related memories should attach there unless a strong reason exists not to.

### Rule 5: The Backend Resolves Synonyms

If the LLM proposes `college` and the tree already has `university`, the backend may reuse `university` if similarity is high.

---

## 11. New Memory Insertion Pipeline

## 11.1 Step 1: Extract Structured Memory

The LLM should produce:

- `operation`
- `fact`
- `importance`
- `entity` optional
- `attribute` optional
- `path_candidates`
- `memory_type` optional
- `update_of` optional

Example:

```json
{
  "operation": "ADD",
  "fact": "The user's CGPA is 8.7 out of 10 at Northbridge University.",
  "importance": 0.8,
  "entity": "northbridge_university",
  "attribute": "cgpa",
  "memory_type": "attribute_fact",
  "path_candidates": [
    ["education", "university", "northbridge_university", "academics", "cgpa"],
    ["education", "academics", "cgpa"]
  ]
}
```

## 11.2 Step 2: Normalize Candidate Paths

Backend normalizes:

- lowercase
- underscores
- canonical names
- synonym resolution

## 11.3 Step 3: Resolve Path Against Existing Tree

At each path level:

1. get current node's children
2. compare proposed label to children
3. if exact match exists, reuse
4. else if semantic similarity exceeds threshold, reuse best match
5. else create new node

## 11.4 Step 4: Insert Memory Leaf

Create leaf node under the resolved final branch.

## 11.5 Step 5: Update Ancestor Summaries

Walk upward and update:

- summaries
- routing embeddings
- optional subtree statistics

---

## 12. Retrieval Architecture For Variable Depth

## 12.1 Main Principle

Traversal should remain tree-based, but should no longer assume fixed levels.

## 12.2 Generic Beam Traversal

Algorithm:

1. start at root
2. score all children
3. keep top `beam_width`
4. for each surviving branch:
   - expand children
   - compute child scores
   - keep top next branches
5. stop when:
   - max depth reached
   - score too low
   - no better child exists
   - branch reaches memory leaves
6. retrieve memory leaves from surviving subtrees
7. rerank final candidates

## 12.3 Recommended Search Parameters

Initial recommended values:

- `beam_width = 2 or 3`
- `max_depth_expansion = 6 to 8`
- `min_branch_score = tunable`
- `max_subtrees_to_collect = 5`
- `final_leaf_candidates = 20`
- `top_results = 5`

## 12.4 Branch Score Formula

Suggested generic branch formula:

```text
branch_score =
  0.65 * sim(query, node.summary_embedding)
+ 0.15 * sim(query, node.label_embedding)
+ 0.10 * lexical_overlap(query, node.label)
+ 0.10 * parent_score
```

## 12.5 Leaf Score Formula

Suggested final leaf formula:

```text
leaf_score =
  0.55 * sim(query, memory_embedding)
+ 0.20 * branch_score
+ 0.15 * importance
+ 0.10 * recency_decay
```

## 12.6 Why This Is Still Tree-Based

This is not flat RAG.

This approach still:

- traverses the tree
- uses subtree summaries
- prunes irrelevant paths
- leverages parent-child structure
- can explain the path chosen

It simply avoids brittle one-path greediness.

---

## 13. Maintenance And Pruning Redesign

## 13.1 Current Maintenance Risks

Current sibling merges can be risky because semantically similar labels may represent different real entities.

Example:

- `school`
- `university`
- `college`

These may be similar in embedding space but not interchangeable in your memory design.

## 13.2 New Merge Rules

Only merge siblings when all are true:

- same parent
- same `node_type`
- semantic similarity above high threshold
- lexical similarity above threshold
- no metadata conflict
- no entity identity conflict

## 13.3 Empty Branch Cleanup

This should become depth-agnostic:

- remove leaves first
- then repeatedly remove empty internal nodes bottom-up

## 13.4 Summary Refresh Jobs

Periodic maintenance should also:

- refresh stale summaries
- recompute subtree embeddings
- validate duplicate branches
- detect drifted synonyms

---

## 14. UI Changes Required

## 14.1 Current Limitation

The UI assumes fixed y-levels:

- domain
- category
- trace
- episode

## 14.2 Required Changes

The visualization should use dynamic depth instead of fixed layer mapping.

Each node should carry:

- `node_type`
- `depth`
- `label`
- `summary`
- `importance`

Tree rendering should:

- compute `y` based on `depth`
- color by `node_type`
- allow deeper paths naturally
- keep trace visualization generic

## 14.3 Trace Panel Changes

The trace panel should display:

- explored branches
- branch scores
- chosen path
- rejected alternatives
- final memories

Instead of fixed steps like:

- select_domain
- select_category
- select_trace

it should support:

- expand_root
- expand_branch
- prune_branch
- collect_leaf_candidates
- rerank_results

---

## 15. Detailed Milestones

## Milestone 1: Retrieval Reliability On Current Tree

### Deliverables

- internal summaries for non-leaf nodes
- summary embeddings used in routing
- beam traversal on current fixed layers
- cleaned retrieval scoring
- improved tracing
- evaluation dataset

### Success Criteria

- wrong-domain rate decreases significantly
- trace clearly explains branch choices
- result quality improves for known benchmark queries

### Estimated Time

- 2 to 4 days

---

## Milestone 2: Structured Insertion Hints

### Deliverables

- updated extractor schema
- candidate path output
- entity and attribute support
- path resolution backend
- improved duplicate handling

### Success Criteria

- fewer duplicate branches
- cleaner insertion consistency
- easier path reuse

### Estimated Time

- 1 to 2 days

---

## Milestone 3: Variable-Depth Schema Migration

### Deliverables

- generic node schema
- dynamic node types
- generic traversal
- dynamic-depth tree rendering
- depth-agnostic maintenance

### Success Criteria

- tree can represent paths of varying length
- retrieval works across arbitrary depth
- insertion remains controlled and stable

### Estimated Time

- 5 to 8 days

---

## 16. Suggested Database Migration Strategy

## 16.1 Approach

Do not mutate the existing DB in place initially.

Instead:

1. create a new versioned schema
2. migrate existing fixed tree into generic nodes
3. verify retrieval on migrated data
4. switch only after evaluation passes

## 16.2 Migration Mapping

Map existing nodes as:

- `domain` -> `domain`
- `category` -> `collection`
- `trace` -> `aspect` or `entity` depending on context
- `episode` -> `memory`

Initially, this mapping can be approximate. Later, insertion can create richer node types.

## 16.3 Why Versioned Migration Is Better

Because this redesign affects:

- schema
- insertion
- retrieval
- pruning
- tracing
- UI

A versioned DB reduces rollback risk.

---

## 17. Evaluation Plan

## 17.1 Create A Query Benchmark Set

Build a fixed benchmark of 30 to 50 queries.

Examples:

- "what is my cgpa?"
- "which university do I study at?"
- "what did I do during my infosys internship?"
- "what is my favorite movie?"
- "when is my birthday?"
- "what does my mother do?"
- "what languages do I speak?"
- "what are my career goals?"

## 17.2 Metrics

Track:

- `hit@1`
- `hit@3`
- `wrong_branch_rate`
- `fallback_rate`
- `average_branch_expansions`
- `average_query_latency`

## 17.3 Acceptance Criteria

For moving from Phase 1 to Phase 3, define success thresholds such as:

- `hit@3 >= 85%`
- `wrong_branch_rate <= 10%`
- latency within acceptable local limits

Thresholds can be tuned later.

---

## 18. Comparison To MemTree And RAPTOR

## 18.1 Current LIHME

- taxonomy tree
- fixed depth
- label-based routing
- greedy traversal

## 18.2 MemTree-Like Direction

- semantic internal summaries
- subtree embeddings
- path-aware retrieval
- compressed but expandable memory branches

## 18.3 RAPTOR-Like Direction

- recursive summarization tree
- cluster-based hierarchy
- good for long-document retrieval
- less directly aligned with personal identity memory

## 18.4 Recommended Direction For LIHME

Closest practical target:

- semantic tree
- controlled variable depth
- beam traversal
- internal summaries
- backend-controlled insertion

This keeps the spirit of tree retrieval while improving reliability.

---

## 19. Risks

## 19.1 Risk: LLM Path Drift

If the LLM invents inconsistent paths, the tree becomes fragmented.

Mitigation:

- backend path resolution
- canonicalization
- synonym mapping
- candidate-path rather than final-path output

## 19.2 Risk: Too Much Depth Hurts Retrieval

If depth increases before retrieval is improved, accuracy may get worse.

Mitigation:

- fix retrieval first
- use beam traversal
- use semantic summaries at every level

## 19.3 Risk: Over-Merging Branches

Aggressive merge heuristics can collapse different entities.

Mitigation:

- merge only when node type, context, and metadata all agree

## 19.4 Risk: Increased Latency

Beam traversal and summary updates can increase cost.

Mitigation:

- small beam widths
- cached embeddings
- incremental summary updates
- capped expansion budget

---

## 20. Recommended Final Order Of Work

## Step 1

Fix retrieval on the current fixed-depth tree.

## Step 2

Add semantic summaries and summary embeddings to internal nodes.

## Step 3

Implement beam traversal and better trace diagnostics.

## Step 4

Upgrade extraction output to structured insertion hints.

## Step 5

Implement backend path resolution and stronger duplicate handling.

## Step 6

Introduce generic node schema and versioned DB migration.

## Step 7

Enable variable-depth insertion.

## Step 8

Replace fixed-layer retrieval with generic traversal.

## Step 9

Update maintenance and UI for arbitrary depth.

---

## 21. Estimated Total Timeline

### Retrieval stabilization only

- 2 to 4 days

### Structured insertion improvements

- 1 to 2 days

### Full variable-depth redesign

- 5 to 8 days

### Overall total

- 8 to 14 days

This estimate assumes focused implementation and testing in the current codebase.

---

## 22. Final Recommendation

The best path is not to jump directly into unlimited tree depth.

The best path is:

1. make traversal reliable
2. make internal nodes semantic
3. make insertion controlled
4. then enable variable depth

If variable depth is added before retrieval and insertion are stabilized, the tree will become more expressive but less reliable.

If you want, I can next produce Version 2 of this document with these additional sections:

- exact proposed database schema
- exact extractor JSON contract
- exact retrieval pseudocode
- exact migration plan from current DB to new DB
- exact engineering task breakdown by file
