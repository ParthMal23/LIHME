# LIHME

Local-first, hierarchical long-term memory for LLM agents.

LIHME gives a locally hosted model (no API, no GPU) persistent recall across sessions. Facts are extracted from conversation in the background, stored in a four-level tree, and retrieved by routing a query down that tree.

![System overview](docs/images/fig1_1_overview.png)

## How it works

**Write path** (background, one job at a time)

1. A memory gate decides whether a message is worth remembering. Regex rules handle clear cases; the LLM is asked only about borderline ones.
2. The extractor asks the LLM for facts as JSON, each with a domain, category, trace and canonical `entity / attribute / value` metadata.
3. Single-valued attributes (age, CGPA, a person's name) replace their previous value instead of piling up duplicates.
4. The fact is inserted as an episode, and the summaries and embeddings of its ancestors are rebuilt.

**Read path** (`search_memory` tool)

1. Abbreviations are expanded (`cgpa`, `bday`, `uni`, ...), keeping the original query.
2. Domains, categories and traces are ranked by exact distance; a small beam of branches is kept at each level.
3. Episodes are scored by relevance, importance and recency.
4. Low-confidence results trigger a wider beam, then keyword search, then a flat search over all episodes.

![H-MEM tree](docs/images/fig2_1_hmem_tree.png)

The tree follows the H-MEM layering (Domain, Category, Memory Trace, Episode) from [Sun & Zeng, 2025](https://arxiv.org/abs/2507.22925).

## Stack

| Layer | Tech |
|---|---|
| Models | Ollama: `qwen2.5:7b` (chat, extraction), `nomic-embed-text` (embeddings) |
| Agent | LangGraph, LangChain tool calling |
| API | FastAPI |
| Storage | SQLite (WAL) + sqlite-vec |
| UI | React, Vite, Tailwind, React Flow |

## v2 in progress

LIHME v2 is a local memory server for CPU-only LLMs that speaks the OpenAI and Ollama chat APIs. The v1 backend described below was removed; the old frontend now lives in `inspector/` and will not build until it is ported.

```bash
pip install -e "server[llamacpp]"
lihme fetch-models
lihme seed --direct      # load the fictional sample profile
lihme serve              # http://127.0.0.1:11435
```

Question eval results (22/25 with the 3B model, recall p95 under 30 ms) are in [docs/eval.md](docs/eval.md).

## Using it

Chat normally and facts are picked up in the background. Slash commands manage memory directly:

| Command | Effect |
|---|---|
| `/remember <fact>` | Store a fact, updating a close match if one exists |
| `/update <fact>` | Replace an existing memory |
| `/delete <query>` | Remove the closest matching memory |
| `/recall <query>` | Show what retrieval returns |

The **Trace** panel replays a retrieval step by step and highlights each node visited in the tree.

| Endpoint | Purpose |
|---|---|
| `POST /chat` | Chat with the agent |
| `POST /trace` | Step-by-step retrieval trace |
| `GET /tree` | Memory tree as React Flow nodes and edges |
| `POST /prune` | Run maintenance: label merge, near-duplicate merge, pruning |

## Docs

- [Architecture](docs/architecture.md)
- [Retrieval redesign plan](docs/retrieval-redesign-plan.md)
- [Codebase assessment](docs/ground-reality.md)
- [Issue log](docs/issues-and-fixes.md)
