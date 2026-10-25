# Question eval

Machine: i7-1165G7 (4 cores / 8 threads), 15.6 GB RAM, no GPU, Windows 11. Model: Qwen2.5-3B-Instruct Q4_K_M via llama.cpp, temperature 0. Method: `lihme eval` loads the fictional Aarav seed straight into a temporary database and sends each of the 25 questions in `seed/aarav/questions.json` as its own session through `/v1/chat/completions`. A reply is correct if it contains any `expected_any` string (case-insensitive). Recall time is the retrieval step alone, taken from the recall layer. Exit check: at least 20/25 correct and recall p95 under 150 ms.

## 2026-10-25: attempt 1: baseline (no tuning)

- Score: 22/25
- Recall: p50 20.7 ms, p95 27.5 ms

| question | reply excerpt |
|---|---|
| When is Aarav's birthday? | Aarav's birthday is on 2026-02-24. |
| What projects has Aarav been working on? | Aarav is currently a software intern doing backend work. He has been learning Rust since March 10, 2026, and he programs in Python for his college projects. However, specific projects he has been work |
| What sports does Aarav play? | Based on the information you've provided, there is no mention of Aarav playing sports. The details include his age, dietary preferences, learning a programming language, hobby, travel habits, and alle |

Suspected data issues (questions and answer key not edited): the answer key holds no birthday fact, so "When is Aarav's birthday?" cannot be answered from memory; the model reported the date the user first introduced themselves. "What projects has Aarav been working on?" and "What sports does Aarav play?" are plain recall misses on the 3B model (the PantryPal and cricket facts did not reach the prompt or were ignored). With 22/25 and p95 under 30 ms the exit check passes, so no tuning was done (0 of the 6 allowed attempts used).

## 2026-10-25: manual client check

`lihme serve` on a temporary seeded data dir, queried with curl on http://127.0.0.1:11435 (Open WebUI is not installed). Question: "where do I study?" at temperature 0.

- `/v1/chat/completions`: "You are currently studying at Northbridge University in Pune. Your main college project involves developing a compiler for a toy language."
- `/api/chat` (stream false): "You are currently studying at Northbridge University in Pune. Your main college project involves developing a compiler for a toy language."

Both mention Northbridge.
