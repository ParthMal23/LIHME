# LIHME v2 Design: Memory for Local Models

Status: draft for review · 2026-10-25

## 1. Intent

LIHME v1 is a chat app with memory built in: a LangGraph agent, a 4-level tree as the only store, and a 7B model that must decide to call a `search_memory` tool. The owner does not like that structure. Research on shipping systems (OpenClaw, Hermes Agent, ChatGPT, Claude, Letta) and on memory papers points to a different shape. See the research report: https://claude.ai/artifact/LRAVCJd49EyDtwzVNceUTv

LIHME v2 is **long-term memory for local LLMs, designed for CPU-only machines**. It runs as a local server that any chat app can talk to instead of talking to the model directly. It remembers the user across sessions, shows them everything it knows, and lets them correct it.

What makes it different from existing memory proxies (ai-memory-gateway, Mem0 self-hosted):

- Built for small models on CPU: no reliance on the model calling tools, learning happens when idle, and the always-loaded profile is cached inside the model as attention state (KV cache) so it costs almost nothing per message.
- Memory the user can see and edit, with every fact linked to the message it came from.
- An experimental "in-model memory" track that measures attention-state memory against text memory on real hardware.

## 2. Goals, non-goals, anti-goals

### Goals
1. Any OpenAI-compatible or Ollama-compatible chat client gains memory by changing only its base URL.
2. The user's stable facts (name, work, study, family, preferences) are recalled correctly across sessions and restarts.
3. When a fact changes ("I moved to Pune"), the new value wins, and the old one is kept as history, not silently deleted.
4. Chatting never waits on memory writes; recall adds under ~150 ms of retrieval time.
5. A memory inspector where the user can browse by topic, see each fact's source message, and edit, retire or delete facts.
6. The profile's attention state is cached and reused, measurably cutting time to first token on CPU.
7. A Lab track that measures in-model memory (attention-state chunks) against the text path, with honest numbers.

### Non-goals
- Multi-user or multi-tenant support. One person, one machine.
- GPU-only techniques that need training (KBLaM, Titans, trained memory modules, Cartridges).
- Storing facts in model weights (fine-tuning, knowledge editing).
- A general agent framework. LIHME remembers; it does not plan or use tools on the user's behalf.
- Cloud services of any kind, including embeddings.

### Anti-goals (failure even if it technically works)
- Losing memory data. Three v1 database wipeouts are the reason for the safety rules in §9.
- Silently wrong memory: overwriting a fact the user didn't change, or answering from a stale value without its date.
- Making chat feel slower than talking to the model directly.
- Memory the user can't inspect or delete.
- Depending on a small model's tool-calling for anything essential.

## 3. Constraints

- **Hardware:** Intel i7-1165G7 (4 cores, 8 threads), 16 GB RAM, no GPU, Windows 11. Everything must be usable on this machine.
- **Local only:** models run on the machine; no network calls except to the local model runtime.
- **Language:** Python 3.11 backend (FastAPI), React + TypeScript + Vite frontend, matching v1.
- **Storage:** SQLite (WAL) with FTS5 and sqlite-vec 0.1.6+, in one database file the user owns.
- **Model files:** GGUF, so the same model files work in llama.cpp and Ollama.
- **Not installed today:** Ollama and llama-cpp-python. Phase 0 installs and verifies them.

## 4. How it's used

1. The user starts LIHME (`lihme serve`). It loads the chat model and opens the API on `http://localhost:11435`.
2. They point their chat app (Open WebUI, LM Studio's client, a script, Continue) at that URL. The app sees an ordinary OpenAI/Ollama endpoint.
3. They chat. Answers already know their profile and pull in relevant past facts and conversations.
4. When they stop chatting for a while, LIHME consolidates: new facts are extracted, changed facts are updated with history, and the profile is rewritten.
5. They open the inspector (`http://localhost:11435/inspector`) to see what LIHME knows, grouped by topic. They can click any fact to see the message it came from, and fix or delete it.
6. Agents that speak MCP (Claude Desktop, Cursor) can also read and write the same memory.

## 5. Architecture

```
chat client ──HTTP──► API layer (OpenAI /v1/chat/completions, Ollama /api/chat)
                          │
                          ▼
                     Prompt assembler ◄── Recall (hybrid search, no LLM)
                          │                      ▲
                          ▼                      │
                     Model runtime ─────────► SQLite store ◄── Consolidator (idle worker)
                     (llama.cpp, KV cache)       ▲                    │
                                                 │                    ▼
                                          Inspector UI / REST / MCP   small model
```

### 5.1 Memory layers

| Layer | What it holds | Where it lives | How it reaches the model |
|---|---|---|---|
| Core | Profile: about 300–500 tokens of the most important stable facts, rendered as text | `profile` table plus a cached KV state file per model | First in the prompt, frozen for the session, attention state reused from cache |
| Recall: facts | Dated entity/attribute/value facts with status and source | `facts` table, FTS5, vec0 | Top results added as text after the profile |
| Recall: episodes | Every conversation turn, verbatim | `turns` table, FTS5, vec0 | Top matching turns (with dates) added as text |
| Topics | Tree of topics that facts belong to (domain → topic → subtopic) | `topics` table | Not sent to the model; used by the inspector and as an optional retrieval filter |
| Lab | Attention-state chunks for frequently recalled facts | `kv_chunks` table plus files | Experimental only, behind a config flag |

### 5.2 Request path (per chat message)

1. Receive the request (streaming or not). Use the client's `messages` as the conversation.
2. Resolve the session: hash of (client id, first user message), or an explicit `X-LIHME-Session` header.
3. Recall: build a query from the last user message plus the previous turn, run FTS5 (BM25) and vector search over facts and turns, and merge with reciprocal rank fusion. Keep top N facts and top M turns within a token budget (defaults: 8 facts, 3 turns, 600 tokens). Only `active` facts are recalled, plus `retired` facts when the query is about the past.
4. Assemble the prompt in this fixed order so the cache works:
   1. System block: LIHME instructions plus the frozen profile for this session (cached prefix).
   2. The client's own system prompt and conversation, except its latest user message.
   3. Recall block: "Things you remember (with dates)", as a system message.
   4. The latest user message.

   Recall changes on every turn, so it sits as late as possible: everything before it (profile and earlier conversation) is identical between turns, and llama.cpp's prefix reuse skips re-reading it. Only the recall block and the new message are evaluated each turn. (Revised 2026-10-25 from profile, recall, conversation, which forced the whole history to be re-read every turn: about 75 s for a 2,000-token chat at the measured 27 tokens/s.) If a chat template rejects a mid-conversation system message, the recall block is prepended to the latest user message instead.
5. Run the model. With the llama.cpp runtime, restore the profile's KV state only when the model's current state does not already start with that profile, then process only the rest of the prompt.
6. Stream the reply back in the client's format.
7. Append the user turn and reply to `turns`, and enqueue the session for consolidation.

The profile is frozen per session (as Hermes does): mid-session profile changes apply to the next session, so the cached prefix stays valid.

### 5.3 Consolidation (idle worker)

Triggers: no chat requests for `idle_seconds` (default 120), or a manual "consolidate now". At most one job runs at a time.

**Yielding to chat (builder's call, recorded here):** chat and consolidation share one loaded model, because a second copy doesn't fit comfortably in 16 GB. When a chat request arrives during consolidation, the in-flight generation is cancelled at the next token (a stopping-criteria hook), and the job resumes later from its last completed step. Each step is therefore idempotent and records progress per candidate. Consolidation uses its own sequence/state, and the profile KV state is restored before the chat request runs.

For each session with unconsolidated turns:

1. **Extract.** Send the new user turn (no summary of earlier turns) to the consolidation model. Use Ollama-style JSON-schema constrained output (llama.cpp grammar) to produce candidate facts: `{entity, attribute, value, value_type, statement, topic_path, valid_from?, importance, source_turn_ids}`. Relative dates are resolved against the turn's timestamp. (Revised 2026-10-26: no hard-coded vocabularies. The model decides what is important and writes free short `entity`/`attribute` labels, the `value`, a short third-person `statement`, and `importance` 0-1. The input carries one line listing the store's most used active labels (up to 10 entities, 30 attributes) so the model reuses them. Code derives `value_type` from the value (ISO date, pure number, else text) and `topic_path` from the labels (`[attribute]` for the user, `["People", entity]` otherwise). Only general guards drop a candidate: the value must be grounded in its source turn (every number as a whole number; dates exempt) and must not be a placeholder. Every drop is logged as `extract.drop`.) (Revised 2026-10-31, fix group B: (a) the previous user turn and the previous assistant turn are sent as read-only context, each clipped to about 300 tokens; `source_turn_index` still points at the target turn only. A value may be grounded in the target turn or the previous user turn, never in assistant text alone, because one-turn input lost referents such as an answer to the assistant's question (review I3). (b) Another person's entity is `relation:first_name` (`friend:kabir`) whenever the name is in the turn or its context, else the bare relation; a name not found in that text falls back to the relation. Relation-only labels made two friends one entity (review C6). (c) An optional `ended` flag marks "no longer true"; such a candidate is never added (review I2).)
2. **Gate (builder's call).** Before extraction, run v1's rule patterns on the *source user turns* (first-person text, which is what they were written for), not on the generated statements. Turns the rules clearly mark as noise (greetings, thanks, pure questions with no personal marker) are skipped. Everything else, including borderline cases, goes to extraction, and the reconcile step's NOOP is the final filter. A fact inside a question ("I'm allergic to peanuts, what can I eat?") is kept because the personal-fact patterns are checked before the question check. The v1 LLM gate call is dropped.
3. **Reconcile.** For each candidate, consider only active facts with the same entity and attribute. If there are none, the candidate is added without a model call. If one has the same value, it is a `NOOP`. Otherwise ask the model, with constrained output and only those same-key facts listed, to choose `ADD`, `UPDATE <fact_id>` or `NOOP`. (Revised 2026-10-25 after the seed replay: shown the 10 nearest facts of any kind, the 3B model matched candidates to unrelated facts and recovered 0 of 35.) (Revised 2026-10-26: no forced single-valued UPDATE and no attribute list. The model decides whether a different value replaces the stored one (`UPDATE`, for example a move) or is a second true value (`ADD`, for example a second hobby). `RETIRE` is not offered to the model; retirement happens through `UPDATE` or the user via the API.) (Revised 2026-10-31, fix group B: the model also sees the user's own words (review I1) and, beside the same-key facts, the 5 nearest active facts of the same entity by vector, so `home_city` can update `city` (review C5); the list stays small and same-entity, which avoids the 2026-10-25 cross-entity mismatches. A relation-only candidate attaches to the single active person with that relation, if there is exactly one. An `UPDATE`/`NOOP` aimed at an id outside the offered list becomes `NOOP` with an `activity_log` note, not `ADD`, which had left two active values. An `ended` candidate retires a same-key fact with an equal value, or the fact the model names via the same list; otherwise it is a logged `NOOP`. A `user/name` candidate whose turn has no first-person naming phrase directly before the name ("my name is", "I'm", "call me"...) becomes a suggestion, never a silent change (review C6).)
4. **Write.** UPDATE and RETIRE never delete. The old fact gets `status=retired` and `valid_to=now`, and the new fact links back via `supersedes`. Every write records `source_turn_ids` and `created_by=consolidator`.
5. **Topics.** Place each new fact into the topic tree. Reuse an existing topic when the label or embedding is close; otherwise create one. Topic labels are normalised with v1's `canonical.normalize_label`.
6. **Profile.** If any profile-relevant fact changed, rebuild the profile: order active facts by the model's `importance` (then most recently recalled, then id), render to text within the token budget, store a new profile version, and invalidate its KV cache. (Revised 2026-10-26: hard-coded attribute classes removed; the model's importance decides.)

User edits in the inspector are written with `created_by=user` and are never overridden by the consolidator. A later conflicting candidate becomes a suggestion the user can accept. (Revised 2026-10-31: when any same-key active fact is user-owned, every outcome except `NOOP`, including `ADD` and an ended retirement, becomes a suggestion; previously only `UPDATE` was covered (review I6).)

### 5.4 Model runtime

One interface, `ModelRuntime`, with two implementations:

- **LlamaCppRuntime (primary)**, using llama-cpp-python in process. It supports token streaming, grammar-constrained JSON, embeddings via a separate embedding model, and saving and restoring KV state. This is the only runtime that supports the cached Core layer and the Lab.
- **OllamaRuntime (fallback)** over HTTP. Text memory only; it relies on Ollama's in-memory prefix reuse. It's useful for users who already run Ollama.

**Model field in requests (builder's call):** LIHME loads one chat model, set in config. `/v1/models` and `/api/tags` list it under the id `lihme` (plus the underlying model name as an alias). The `model` field in requests is accepted and ignored; changing the model means editing config and restarting. No hot-swapping.

Default models (configurable, chosen for this CPU):

| Role | Default | Why |
|---|---|---|
| Chat | Qwen2.5-3B-Instruct Q4_K_M | Responsive on 4 cores; 7B is optional for quality |
| Consolidation | Same 3B model | Runs only when idle; quality matters more than speed here |
| Embeddings | nomic-embed-text v1.5 GGUF, with `search_query:` / `search_document:` prefixes | Small, proven on CPU; v1 already uses it |

Model changes invalidate KV caches and embeddings. Embeddings record their model id, and a re-embed job runs in a fresh table, then swaps (never DELETE+INSERT loops on a live vec0 table).

### 5.5 Data model (SQLite)

```sql
sessions   (id, client, started_at, last_seen_at, profile_version_id, consolidated_through_turn_id)
turns      (id, session_id, role, content, created_at, tokens)
facts      (id, entity, attribute, value, value_type, statement, importance,
            status CHECK(status IN ('active','retired','deleted')),
            valid_from, valid_to, supersedes_id, topic_id,
            created_by CHECK(created_by IN ('consolidator','user','import')),
            created_at, updated_at, last_recalled_at)
fact_sources (fact_id, turn_id)
topics     (id, parent_id, label, summary, created_at)
profile_versions (id, text, token_count, fact_ids_json, created_at)
kv_cache   (id, profile_version_id, model_id, path, n_tokens, created_at)
embeddings_meta (table_name, model_id, dims, created_at)
facts_fts  USING fts5(statement, entity, attribute, value, content='facts')
turns_fts  USING fts5(content, content='turns')
fact_vec   USING vec0(fact_id INTEGER PRIMARY KEY, embedding FLOAT[768])
turn_vec   USING vec0(turn_id INTEGER PRIMARY KEY, embedding FLOAT[768])
-- Lab only
kv_chunks  (id, fact_id, model_id, path, n_tokens, created_at)
```

"Deleted" facts have their text blanked and their vector removed; the row stays so that history links don't dangle.

`created_by` also allows `'mcp'`. `turns` gets a `redacted INTEGER NOT NULL DEFAULT 0` column.

**Forgetting (builder's call):** deletion must actually remove content from everything the model can see.
- Deleting a fact also offers to redact its source turns (default on). A redacted turn's text is replaced with `[removed]`, and its FTS row and vector are deleted inside one transaction.
- The user can delete a single turn or a whole session from the inspector, with the same purge.
- Retrieval, export, re-embedding and profile building all skip deleted facts and redacted turns.
- Deletions are applied to backups only by rotation; the inspector says so plainly.

### 5.6 Interfaces

- **Chat:** `POST /v1/chat/completions` and `GET /v1/models` (OpenAI); `POST /api/chat`, `POST /api/generate` and `GET /api/tags` (Ollama). Streaming is supported on both.
- **Memory REST:** `GET/PATCH/DELETE /memory/facts/{id}`, `GET /memory/facts?topic=&q=&status=`, `GET /memory/topics`, `GET /memory/profile`, `POST /memory/consolidate`, `GET /memory/turns/{id}`, `POST /memory/export`, `POST /memory/import`.
- **MCP server (stdio):** tools `remember(statement)`, `recall(query)`, `forget(fact_id)`, `profile()`. **Builder's call:** the MCP process is a thin client of the running `lihme serve` over the memory REST API, so models load only once. If the server isn't running, every tool returns a clear "start `lihme serve` first" error. `remember` stores the statement as a pending user turn tagged `mcp`; the consolidator reconciles it like any other turn, and facts it produces are `created_by='mcp'`.
- **Import/export:** Markdown in OpenClaw/Hermes style (`USER.md` for the profile, `MEMORY.md` for facts, `memory/YYYY-MM-DD.md` for daily notes) plus a full JSON export. No v1 data is imported: v2 starts with an empty memory.

### 5.7 Inspector UI

It reuses v1's React Flow tree components. Views:

- **Topics:** a tree of domains and topics; select one to list its facts.
- **Fact detail:** statement, value, dates, status and history chain (supersedes), plus the source messages with links to the full conversation.
- **Edit:** change the value or statement, retire, delete, or move to another topic. Edits are marked `created_by=user`.
- **Profile:** the current profile text, its version history, and the facts it came from.
- **Activity:** the consolidation log (what was added, updated or retired, and when), plus pending suggestions that conflict with user edits.
- **Playground:** a minimal chat panel that shows which memories were injected for each reply. This replaces v1's trace panel.

## 6. What carries over from v1

| Keep | Change | Drop |
|---|---|---|
| `canonical.py` (aliases, label normalisation) | Gate: rules only, run on candidates, and fix the question case | LangGraph agent and tool-calling retrieval |
| `synonyms.py` query expansion (feeds the FTS query) | Tree: becomes topics for browsing, no longer the retrieval path | Beam routing and score-propagation weights |
| React tree components and styling | Pruning: no automatic deletion; only retire and decay recall priority | Multiplicative decay score and automatic pruning |
| Test infrastructure (isolated DB fixture) | Extraction: constrained JSON instead of json-repair | `json-repair` dependency |

v2 is built in new top-level folders (`server/`, `inspector/`). v1 stays in `backend/` and `frontend/` until Phase 2 passes its exit criteria, then it is removed in one commit (git history keeps it).

## 7. Phases

Durations are rough estimates for one person working evenings.

### Phase 0: Foundations (2–3 days)
- Install llama-cpp-python (CPU wheel) and download GGUF models: Qwen2.5-3B-Instruct Q4_K_M and nomic-embed-text v1.5.
- Scaffold `server/` (FastAPI app, config file, logging, `lihme` CLI with `serve`, `consolidate`, `import`, `export`, `backup`).
- `ModelRuntime` interface with LlamaCppRuntime: chat, streaming, grammar-constrained JSON, embeddings.
- Measure baseline speed on this machine: prefill and generation tokens per second for 3B and 7B.

**Exit:** `lihme serve` answers a chat request with streaming; JSON output is schema-valid on 20/20 tries; baseline numbers recorded in `docs/perf.md`.

### Phase 1: Store (2–3 days)
- Schema from §5.5 with migrations, WAL mode, foreign keys, FTS5 and vec0.
- Repository layer: facts, turns, topics, profile, with every write in a transaction.
- Automatic backup (`VACUUM INTO`) before migrations and before each consolidation run, keeping the last 10.
- Fictional seed persona for testing (decided by the owner: no v1 data is imported). `seed/` holds:
  - multi-session conversation transcripts for "Aarav Mehta" (a CS student at Northbridge University, with family, work, preferences and a few facts that change across sessions), written from v1's `seed_test_data.py` facts;
  - an answer key of facts expected after consolidation.

  `lihme seed --direct` loads the answer-key facts straight into the store (with the transcripts as their source turns, `created_by='import'`), so Phase 2 can be tested before consolidation exists. Phase 3 replays the same transcripts through consolidation instead.

**Exit:** `lihme seed --direct` on an empty database produces the answer-key facts with source links; a crash mid-write (simulated) leaves the database consistent; backup and restore round-trips.

### Phase 2: Proxy and recall (4–5 days)
- OpenAI and Ollama endpoints from §5.6, streaming and non-streaming.
- Session resolution, turn logging.
- Hybrid recall (FTS5 + vector, reciprocal rank fusion, token budget) with embedding prefixes.
- Prompt assembly in the fixed order from §5.2, with dates on recalled items.
- Works end to end with Open WebUI and a plain `curl`/Python client.

**Exit:** with the seed persona loaded, 25 personal questions about it (adapted from v1's routing benchmark queries, each with an expected answer) are answered correctly at least 20 times; recall adds under 150 ms; v1 code removed.

### Phase 3: Consolidation (4–6 days)
- Idle scheduler that yields to chat.
- Extract → gate → reconcile → write → topics → profile, as in §5.3.
- Conflict rules: the model decides replace vs second value, user edits win, retire instead of delete.
- Consolidation log.

**Exit:** replaying the seed transcripts into an empty database reproduces at least 80% of the answer-key facts, and scripted multi-session scenarios pass: a new fact is learned; a changed fact updates with history ("moved to Pune" retires the old city); a fact in a question is kept; small talk adds nothing; a user-edited fact is not overwritten.

### Phase 4: Core KV cache (2–3 days)
- Save the profile prefix's KV state per profile version and model; restore it at session start.
- Invalidate on profile or model change; cap cache files on disk.
- Measure time to first token with and without the cache across 10 sessions.

**Exit:** answers are identical with and without the cache (same seed and temperature 0); time to first token with the cache is reported in `docs/perf.md`.

### Phase 5: Inspector (4–5 days)
- Memory REST API from §5.6.
- Views from §5.7, reusing v1 components.

**Exit:** the user can find a fact by topic or search, see its source message, edit it, and see the edit reflected in the next chat.

### Phase 6: Integrations (2–3 days)
- MCP server (stdio) with the four tools.
- Markdown import/export compatible with OpenClaw/Hermes layouts, plus JSON export.

**Exit:** Claude Desktop can `recall` and `remember` through MCP; export → wipe → import reproduces the same facts and profile.

### Phase 7: Lab (1–2 weeks, open-ended)
- **E1 chunk attention memory:** precompute KV state for each active fact; at request time load the top-k fact chunks after the profile, with position handling as in TurboRAG "reordered" and APE-style attention scaling where llama.cpp allows. Compare against the text recall block on the Phase 2 question set and the Phase 3 scenarios: accuracy, time to first token, disk use.
- **E2 episodic attention (optional):** run EM-LLM's training-free approach on a 1.5B model through PyTorch on CPU, if feasible, on the same question set.

**Scope (builder's call):** E1 may use llama.cpp's low-level C API through llama-cpp-python's ctypes bindings (per-sequence state save/load, sequence copy, position shift). No forks or C++ patches. Attention scaling is attempted only if reachable through that API; otherwise E1 runs with position reordering alone, and the write-up says so. If the runtime fell back to `llama-server` in Phase 0, E1 is written up as infeasible on that runtime.

**Exit:** a written results page (`docs/lab.md`) with numbers and a ship / don't-ship decision for each experiment. Negative results are acceptable outcomes.

### Phase 8: Release (1–2 days)
- README rewrite: what it is, setup, client configuration, inspector GIF, performance table, Lab results.
- Packaging: `pipx install` or a single `pip install`; Docker is optional.

**Exit:** a fresh clone on this machine goes from zero to chatting with memory by following the README.

## 8. Testing

- Unit tests for the store, recall ranking, prompt assembly, reconciliation rules and profile building, using an isolated temporary database.
- Integration tests for the API endpoints with a tiny GGUF model (or a fake runtime) so tests run fast on CPU.
- Scenario tests (Phase 3) run against the real 3B model, marked slow and run before each release.
- Coverage target: 80% for `server/` excluding runtime glue.

## 9. Data safety rules (non-negotiable)

1. Never run DELETE+INSERT loops on a live vec0 table. Re-embedding builds a new table and swaps names in a transaction.
2. Back up before every migration and every consolidation run.
3. No automatic deletion. Only the user deletes; the system retires.
4. Tests never touch the real database (`LIHME_DB` must point to a temp path under pytest).
5. Startup never rewrites existing data.

## 10. Risks

| Risk | Mitigation |
|---|---|
| 3B extraction quality is too low | Constrained output, general grounding guards, user review in the inspector; allow the 7B model for consolidation |
| CPU too slow for 7B chat | 3B default; KV-cached profile; small recall budget |
| llama-cpp-python wheels fail on Windows | Fall back to the prebuilt `llama-server` binary over HTTP, which also supports slot save/restore |
| Client apps send the full history each time, so duplicate turns get logged | Deduplicate turns by session plus content hash |
| Lab results are negative | Expected possibility; publish them as findings |

## 11. Left to the builder

- Library choices inside the stack (e.g. the migration tool, the UI component library).
- Exact recall budget defaults and fusion constants, tuned during Phase 2.
- Topic placement thresholds.
- Profile rendering format, within the token budget.
- Code layout inside `server/` and `inspector/`.
