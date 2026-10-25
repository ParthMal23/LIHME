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

### Findings

All three misses are lexical recall misses, not data or model problems:

- Birthday: the FTS query `"aarav" OR "birthday"` cannot match "Aarav was born on 12 August 2004." (answer key line 4, `birth_date`), and SYNONYM_MAP had no `birthday` entry.
- Projects and sports: FTS uses the default unicode61 tokenizer with no stemming, so "projects" does not match "project", "sports" does not match "sport", and "play" does not match "plays".

The baseline already passes the exit check (22/25, p95 under 30 ms). The two changes below are logged as separate attempts: attempt 2 adds the birthday synonym, attempt 3 stems FTS tokens with porter.

## 2026-10-25: manual client check

`lihme serve` on a temporary seeded data dir, queried with curl on http://127.0.0.1:11435 (Open WebUI is not installed). Question: "where do I study?" at temperature 0.

- `/v1/chat/completions`: "You are currently studying at Northbridge University in Pune. Your main college project involves developing a compiler for a toy language."
- `/api/chat` (stream false): "You are currently studying at Northbridge University in Pune. Your main college project involves developing a compiler for a toy language."

Both mention Northbridge.

## 2026-10-25: attempt 2: expand birthday to born in SYNONYM_MAP

- Score: 23/25
- Recall: p50 24.4 ms, p95 30.4 ms

| question | reply excerpt |
|---|---|
| What projects has Aarav been working on? | Aarav is currently a software intern doing backend work. He has been learning Rust since March 10, 2026, and he programs in Python for his college projects. However, specific projects he has been work |
| What sports does Aarav play? | Based on the information you've provided, there is no mention of Aarav playing sports. The details include his age, dietary preferences, learning a programming language, hobby, travel habits, and alle |

## 2026-10-25: attempt 3: porter-stemmed FTS (migration 0002)

- Score: 25/25
- Recall: p50 27.1 ms, p95 30.9 ms


## 2026-10-25: Seed replay (Phase 3 exit)

`lihme seed --replay` (or `pytest -m slow tests/scenarios`) logs the six Aarav sessions as turns, runs real consolidation (Qwen2.5-3B, CPU), and matches active DB facts to the active answer-key facts on canonicalized `(entity, attribute, value)`. Extras are reported, never failed on. Exit check: at least 80% of the 35 active key facts.

| attempt | change | matched/expected |
|---|---|---|
| 1 | baseline prompt | 1/35 (3%) |
| 2 | prompt: relationship-word entities for relatives, no weather or passing places, visited_place/company/university guidance, generic few-shot example | 0/35 (0%) |

Diagnosis (stopped after attempt 2, under 60%): extraction is mostly right at candidate level (attempt 2 produced candidates for about 25 of the 35 key facts: age, birth_date, cgpa, allergy, father/mother names, favorites, visited_place, pune, kestrel_labs). The facts are then lost in reconcile, not extraction:

- `decide()` offers the 10 nearest active facts of any entity/attribute; the model answers NOOP or UPDATE against an unrelated fact (for example a hobby candidate NOOP against the `user/name` fact). 28 of 37 decisions were NOOP, so those candidates were dropped. Attempt 2 ended with 1 active fact.
- Spurious `user/name` candidates (values such as "user", "kabir", "diya", and in attempt 2 a leaked few-shot name) hit the single-valued shortcut (`UPDATE same[0]`), which chain-retires the real name.
- Remaining extraction errors: relative names still sometimes emitted with entity `user`; weather chat produced candidates (`city/unknown`, `routine/breezy_evenings`).

Fixes outside the permitted scope (prompt, canonical synonyms): in `decide()`, only same entity+attribute facts should be eligible for NOOP/UPDATE/RETIRE (a candidate with no same-key fact is an ADD, no LLM call), and extraction should be per user turn or drop candidates whose attribute is `name` with entity `user` and a value unrelated to the text.
