This document describes LIHME v1 (removed in v2).

# Architecture

**Analysis Date:** 2026-03-20

## Pattern Overview

**Overall:** Hierarchical Memory Engine with Foreground/Background Worker Separation

**Key Characteristics:**
- Two-process model: foreground LangGraph agent handles chat; background asyncio workers handle memory extraction and maintenance
- H-MEM (Hierarchical Memory) 4-layer tree: Domain → Category → Trace → Episode
- All computation is fully local — no cloud services; Ollama serves both chat LLM and embedding model
- SQLite with sqlite-vec virtual table for hybrid relational + vector storage
- Memory gate (rule-based first, LLM fallback) guards which user messages enter the extraction pipeline

## Layers

**API/Entry Layer:**
- Purpose: HTTP surface, session management, request routing, background task orchestration
- Location: `backend/app/main.py`
- Contains: FastAPI app, lifespan manager, route handlers (`/chat`, `/tree`, `/trace`, `/prune`, `/health`, `/memories`), `asyncio.Queue`-based extraction worker, periodic maintenance scheduler
- Depends on: Agent layer, Memory layer, Gate
- Used by: Frontend via HTTP

**Agent Layer:**
- Purpose: Stateful LangGraph reasoning loop with tool-calling; decides when and what to retrieve from memory
- Location: `backend/app/agent/graph.py`, `backend/app/agent/tools.py`
- Contains: `build_graph()` compiles a LangGraph `StateGraph`; `search_memory` LangChain tool; beam-based hierarchical routing logic; keyword fallback search
- Depends on: Core embeddings, Memory database layer, Pruner (for scored search)
- Used by: API layer on every `/chat` request

**Memory Layer:**
- Purpose: Persistence, tree structure management, extraction, maintenance, canonical metadata
- Location: `backend/app/memory/`
- Contains:
  - `database.py` — SQLite schema, node CRUD, `insert_episode`, `rebuild_internal_nodes`, `touch_episodes`, `rank_nodes_by_distance`
  - `extractor.py` — LLM-driven fact extraction, entity resolution, label routing, ADD/UPDATE/NOOP operations
  - `gate.py` — Rule-based + LLM-fallback memory worthiness classifier
  - `pruner.py` — `composite_score`, `temporal_decay`, SSDP branch merging, `scored_search_within_subtree`
  - `canonical.py` — Entity/attribute/value normalization, `SINGLE_VALUED_ATTRIBUTES`, `infer_metadata_from_memory`
  - `commands.py` — `/remember`, `/update`, `/delete`, `/recall` slash-command bypass handlers
  - `tracer.py` — Debug tracing of hierarchical retrieval path (mirrors routing in tools.py)
- Depends on: Core layer (embeddings, config)
- Used by: API layer, Agent layer

**Core Layer:**
- Purpose: Shared config and utilities used everywhere
- Location: `backend/app/core/`
- Contains:
  - `config.py` — `DB_PATH`, `OLLAMA_BASE_URL`, `CHAT_MODEL`, `EMBED_MODEL`, `EMBED_DIM`
  - `embeddings.py` — `get_embedding()` (calls Ollama nomic-embed-text), `normalize_vector()` (L2 normalization)
- Depends on: Nothing (leaf layer)
- Used by: All other backend layers

**Frontend Layer:**
- Purpose: Chat UI and interactive H-MEM tree visualizer
- Location: `frontend/src/`
- Contains:
  - `App.tsx` — Root: session management, chat send, tab switcher (Chat | Memory Tree)
  - `components/TreeView.tsx` — React Flow canvas rendering the live H-MEM tree; polls `/tree`; supports node highlight
  - `components/HMemNode.tsx` — Custom React Flow node component styled by layer (domain/category/trace/episode)
  - `components/TracePanel.tsx` — Side panel for running `/trace` queries and highlighting retrieved nodes
- Depends on: Backend REST API (`/chat`, `/tree`, `/trace`)
- Used by: End user via browser

## Data Flow

**Chat Request (Foreground):**

1. User sends `POST /chat` with `{message, session_id}`
2. `main.py` checks for slash command via `parse_command()` → if found, routes to `execute_command()` bypassing the LLM
3. Otherwise, injects message into session history and calls `graph.ainvoke({"messages": history})`
4. LangGraph `agent_node` calls `ChatOllama(qwen2.5:7b)` with system prompt + history
5. If model emits tool calls, `ToolNode` executes `search_memory(query)` which performs hierarchical beam routing: embed query → rank domains by L2 distance → beam into categories → beam into traces → `scored_search_within_subtree`
6. Agent produces final reply; `get_and_clear_retrieved_ids()` collects which episode IDs were used
7. `touch_episodes(retrieved_ids)` refreshes `last_accessed` timestamps only for used memories
8. Response returned to client; tree refresh triggered by increment of `treeRefreshKey`

**Background Extraction (After Each Chat Turn):**

1. Main thread enqueues an extraction job onto `_extraction_queue`
2. `_extraction_worker()` dequeues and calls `classify_memory_worthiness(latest_user_message)` (gate)
3. Gate: rule patterns checked first (high-value patterns, stable declarative facts, noise detection); borderline cases escalate to LLM
4. If gate returns `"save"`, `extract_and_store(conversation_text)` is called
5. Extractor calls Ollama (temperature=0.1) with structured JSON prompt; parses fact list with retry fallback
6. For each fact: canonical entity/attribute/value extracted → labels resolved against existing tree → ADD/UPDATE/NOOP applied
7. On write, `refresh_ancestor_chain(episode_id)` rebuilds internal node summaries and re-embeds them bottom-up (trace → category → domain)

**Maintenance (Every 10 Minutes):**

1. `_maintenance_worker()` wakes, calls `run_maintenance()`
2. Pruner applies `composite_score = relevance * importance * temporal_decay` to all episodes
3. Episodes below `MIN_SCORE_THRESHOLD=0.05` are deleted
4. SSDP: episodes with cosine similarity > `MERGE_SIMILARITY_THRESHOLD=0.95` are collapsed into one

**Tree Visualization:**

1. Frontend `TreeView` fetches `GET /tree`
2. API queries all nodes, computes subtree-centered positions recursively, returns React Flow node/edge format
3. `TracePanel` submits `POST /trace` to walk retrieval path step-by-step; highlights matching nodes

**State Management (Frontend):**
- Session history lives in React component state (`useState<Message[]>`)
- `sessionId` is a client-generated UUID-like string scoped to a browser session
- Backend `_sessions` dict holds the full LangChain message list per `session_id` (in-memory, not persisted to disk)

## Key Abstractions

**H-MEM Node:**
- Purpose: Unified tree node representing any of the 4 memory layers
- Examples: `backend/app/memory/database.py` (`nodes` table, `create_node`, `insert_episode`)
- Pattern: Single `nodes` table with `layer` column discriminator; episodes are leaves with `content`; internal nodes carry a computed `summary` for semantic routing

**LangGraph Agent Graph:**
- Purpose: Stateful reasoning loop with tool-use
- Examples: `backend/app/agent/graph.py` (`build_graph`)
- Pattern: `StateGraph(MessagesState)` → `agent` node → conditional edge on tool_calls → `tools` node → back to `agent` → END

**Beam Routing:**
- Purpose: Navigate the H-MEM tree by ranking child nodes via exact L2 distance and keeping a compact beam of plausible branches
- Examples: `backend/app/agent/tools.py` (`_select_beam_nodes`, `_route_through_domains`)
- Pattern: Default beam=2; wide beam=5 on low-confidence fallback; keyword search as final fallback

**Memory Gate:**
- Purpose: Filter messages before expensive LLM extraction
- Examples: `backend/app/memory/gate.py` (`classify_memory_worthiness`)
- Pattern: Rule-first (regex patterns), LLM escalation only for borderline cases (memory saves per-message not per-turn)

**Canonical Metadata:**
- Purpose: Stable entity/attribute/value identity to detect and replace single-valued duplicates
- Examples: `backend/app/memory/canonical.py`, `backend/app/memory/database.py` (`entity`, `attribute`, `value_text`, `single_valued` columns)
- Pattern: Before inserting, `infer_metadata_from_memory` extracts structured metadata; `find_episode_by_metadata` checks for existing fact with same identity

## Entry Points

**FastAPI Server:**
- Location: `backend/app/main.py`
- Triggers: `uvicorn app.main:app` (started externally, port 8000)
- Responsibilities: DB init, internal node rebuild on startup, LangGraph compilation, extraction queue creation, CORS configuration, all API routes

**React Dev Server:**
- Location: `frontend/src/main.tsx`
- Triggers: `npm run dev` via Vite (port 5173)
- Responsibilities: Mounts `<App />` into DOM; Vite proxies `/chat`, `/tree`, `/trace` to backend at port 8000

## Error Handling

**Strategy:** Exceptions are logged and swallowed in background workers; foreground requests propagate errors to the client

**Patterns:**
- `_extraction_worker` wraps each job in `try/except Exception` with `logger.exception`; failed extractions are silently discarded (no retry)
- `_maintenance_worker` wraps maintenance runs similarly
- `gate.py` catches LLM failures and returns `{"decision": "ignore", "reason": "llm_gate_failed", "source": "fallback"}`
- `extractor.py` has a two-round retry on JSON parse failure; final fallback is `[{"operation": "NOOP"}]`
- `search_memory` tool returns plain-text error strings; no exceptions propagate to the agent

## Cross-Cutting Concerns

**Logging:** `logging.basicConfig(level=logging.INFO)` in `main.py`; each module gets `logger = logging.getLogger(__name__)`; all significant events logged with key parameters

**Validation:** Pydantic `BaseModel` for API request/response shapes; no input sanitization beyond what Pydantic provides

**Authentication:** None — single-user local application; no auth middleware

**Embedding Normalization:** All vectors normalized to unit L2 before storage via `normalize_vector()` in `embeddings.py`; `_serialize_vector()` in `database.py` applies normalization again as a safety net before writing to sqlite-vec

---

*Architecture analysis: 2026-03-20*
