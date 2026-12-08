# LIHME

Local-first long-term memory for LLM chat, running entirely on a CPU.

LIHME is a small server that sits between any chat app and a local model. It speaks the OpenAI and Ollama chat APIs, so existing clients work unchanged. While you chat, it recalls what it knows about you. While you are idle, it reads the conversation in the background and turns it into durable facts. No cloud, no API keys, no GPU.

## How it works

```mermaid
flowchart LR
    client["Chat app<br/>(OpenAI or Ollama API)"] --> api["LIHME server<br/>127.0.0.1:11435"]
    api --> prompt["Prompt builder<br/>profile, history, recall"]
    prompt --> gate["Runtime gate<br/>chat always first"]
    gate --> model["llama.cpp<br/>Qwen2.5-7B on CPU"]
    api --> sessions["Session log<br/>new turns only"]
    prompt --> recall["Hybrid recall<br/>FTS5 + sqlite-vec"]
    sessions --> store[("SQLite store")]
    recall --> store
    worker["Idle consolidation<br/>extract, reconcile, profile"] --> store
    worker -. "only when idle" .-> gate
```

**Chat path**

1. A request arrives on `/v1/chat/completions` or `/api/chat`. New turns are logged; repeated history is recognised and not stored twice.
2. The prompt is assembled in a fixed order: a stable profile of the user, then the conversation, then a short recall block of relevant facts, then the latest message. Keeping the profile and history first lets llama.cpp reuse its cached work between messages.
3. Recall combines keyword search (SQLite FTS5 with stemming) and vector search (sqlite-vec over nomic-embed-text embeddings).

**Background path (consolidation)**

1. After a period of inactivity, a worker reads the new turns. A rule-based filter skips small talk.
2. The model extracts candidate facts from each user message, with the previous exchange as read-only context. The model decides what is worth remembering and how to label it. It is shown the labels already used in this user's memory, so the vocabulary stays consistent without a hard-coded list.
3. Every candidate must be grounded in the user's own words. Invented values and placeholders are dropped and logged.
4. Reconciliation compares each candidate with existing facts about the same person. The model decides whether it is new, a change, or a repeat, and statements like "not anymore" retire the old fact. History is kept: facts are superseded or retired, never deleted. Facts the user edited by hand are never overwritten; conflicts become suggestions.
5. A token-budgeted profile is rebuilt from the most important facts.

**Built for a laptop**

- Chat always wins. Background work stops within a moment when a message arrives, and the conversation's cached state is restored afterwards, so the model does not re-read the whole chat.
- Runs are resumable. Candidates are stored before they are applied, the database is backed up before each run, and transient failures are retried on the next idle period.
- Text in any script is handled, and long pastes are split to fit the model's context.

## Stack

| Layer | Tech |
|---|---|
| Models | Qwen2.5-7B-Instruct (Q4_K_M) via llama-cpp-python; nomic-embed-text v1.5 for embeddings; Ollama as an optional runtime |
| Server | Python 3.11, FastAPI |
| Storage | SQLite (WAL), FTS5, sqlite-vec |
| Tests | pytest, with a fake runtime for fast tests and real-model tests marked `slow` |

## Quick start

```bash
cd server
pip install -e ".[llamacpp]"
lihme fetch-models        # downloads the chat and embedding models (about 4.8 GB)
lihme serve               # http://127.0.0.1:11435
```

Point any OpenAI- or Ollama-compatible client at `http://127.0.0.1:11435`.

Endpoints: `/v1/chat/completions`, `/v1/models`, `/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/health`.

Other commands:

| Command | What it does |
|---|---|
| `lihme seed --direct` | Load a fictional sample profile |
| `lihme seed --replay` | Replay the sample conversations through consolidation and score the result |
| `lihme consolidate` | Run consolidation once, now |
| `lihme monitor` | Live web page for a running replay: progress, facts, activity and the memory tree |
| `lihme bench` | Measure prefill and generation speed on this machine |
| `lihme backup` / `restore` / `export` / `import` | Manage the memory database |

Settings live in `~/.lihme/config.toml`; see [server/lihme.example.toml](server/lihme.example.toml).

## Tests

```bash
cd server
pip install -e ".[llamacpp,dev]"
pytest -m "not slow"      # fast suite, no model needed
pytest -m slow            # real-model and end-to-end scenario tests
```

## Work in progress

LIHME is under active development. Current focus:

- Improving the accuracy of fact extraction and reconciliation
- A self-organising memory tree that groups facts by meaning and tidies itself while idle
- Complete deletion when the user asks to forget something
- Caching the profile's model state so replies start faster
- An MCP server and a browser-based memory inspector

## Design

- [v2 design](docs/superpowers/specs/2026-10-25-lihme-v2-design.md)
- [Build plan](docs/superpowers/plans/2026-10-25-lihme-v2.md)
- [Performance notes](docs/perf.md)

The first version of LIHME (a LangGraph agent with a four-level H-MEM tree, after [Sun & Zeng, 2025](https://arxiv.org/abs/2507.22925)) is preserved in the git history.
