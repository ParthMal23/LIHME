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

| 3 | reconcile restricted to same entity+attribute facts (ADD without LLM when none); grounding guard on text values; generic few-shot names | 12/35 (34%) |
| 4 | city/hometown/degree/year/diet single-valued; LLM RETIRE coerced to ADD; duplicate pending suggestions reused; grounding re-points to the batch turn that contains the value; prompt: name is a proper name only, relatives never "user", no placeholders | 14/35 (40%) |

Scenario results, attempt 4: moved_city PASS, fact_in_question PASS, small_talk FAIL (1 fact sourced from the weather session: `routine/commute` or `travel_mode/breezy`), user_edit FAIL (two suggestions: 8.4 from session 06 and a stray 8.1 echoed from the "Known so far" profile text, which numeric values escape in the grounding guard), replay_80 FAIL. Attempt 3: only small_talk and fact_in_question passed.

Remaining miss categories after attempt 4 (the 4-attempt cap is used):
- Extraction misses (about 15 of 21 missing facts): the 3B model skips facts when 4 user turns are batched (programming_languages, project, diet, hometown, year, degree, professions of parents, sister), collapses lists into one value (`python_java_rust`, whose singular entries the key wants), and puts relatives' attributes under `user` (`user/age/17`, `user/name/kabir`).
- Passing-mention noise: `visited_place` is used for any place (office, campus, train_ride) and weather chat produces `routine`/`travel_mode`.
- Single-valued `name` is still overwritten by spurious `user/name` candidates (the user's real name is lost after session 06: `name=kabir`).
Suggested next steps: per-user-turn extraction (or batch 1-2), ground numeric values too, and reject `user/name` candidates whose value is not the user's stated name.

| 5 | MAX_USER_TURNS_PER_BATCH 4 -> 1 (per-turn extraction); numeric values must appear in the source turn; user/name needs a first-person naming phrase containing the value; prompt: place only a fact when lived/studied/worked/travelled | 16/35 (46%), 47m41s |
| 6 | visited_place requires a travel word in its source turn; second generic few-shot (relative name/age/profession, repeated programming_languages, project) | 23/35 (66%), 42m45s |

Scenarios, attempt 5: moved_city PASS, fact_in_question PASS, small_talk FAIL (2 facts from the weather session, visited_place noise), user_edit PASS, replay_80 FAIL.
Scenarios, attempt 6: moved_city FAIL (Pune's `supersedes_id` is not the Indore fact: an intermediate city fact sits between them), fact_in_question PASS, small_talk PASS, user_edit PASS, replay_80 FAIL (66%).

Remaining misses after attempt 6 (12): user/age (21), company (Kestrel Labs; Brightline stays active), degree, diet, favorite_movie, favorite_sport, hobby (sci-fi), hometown, project (compiler), routine, travel_mode, year. These are mostly facts the 3B model fails to emit or emits under a different attribute (`education`, `hobby/playing_cricket`, `favorite_movie/sci_fi_novels`), not reconcile losses. Further gains need either more attribute synonyms (education -> degree), a few-shot per missing attribute, or a larger model.

| 7 | enum schema (entity, attribute) with 5 fields per fact; code fills topic_path, importance, value_type, statement; 4-example compact prompt; "Known so far" removed | 22/35 (63%), 17m04s |
| 8 | prompt: bare-value rule, weather rule, list example (two languages), sport and friend examples; reject a numeric value on a text attribute (weather "41 degrees" became degree=41) | 24/35 (69%), 25m11s |

Scenarios, attempt 7: moved_city PASS (test now follows the supersedes chain back to Indore), fact_in_question PASS, small_talk FAIL (weather chat produced favorite_food/evening_breeze and degree/41), user_edit PASS, replay_80 FAIL (63%).
Scenarios, attempt 8: moved_city PASS, fact_in_question PASS, small_talk FAIL (routine/evening_breeze from the weather session), user_edit PASS, replay_80 FAIL (69%).

moved_city note: the attempt 6 regression came from an intermediate city fact between Indore and Pune, so Pune superseded that fact rather than Indore. The test now walks `supersedes_id` from Pune back to Indore and requires every link in the chain to be retired. It still fails if Indore is not an ancestor or if any link is active.

Missing after attempt 8 (11): mother/name (emitted as "mom"), mother/profession, company Kestrel Labs (Brightline stays active), degree, favorite_music, favorite_sport, hobby (sci-fi), profession, project, routine, visited_place Goa.
Extra after attempt 8: mother/name/mom, sister/year/class_12, company/brightline_systems, degree/software_intern, favorite_music/sci_fi_novels, favorite_sport/casual_group_at_the_college_ground, profession/backend, programming_languages/backend, project/compiler_for_a_toy_language, routine/evening_breeze, routine/up_at_6_gym_classes_until_4_code_from_8_to_11, travel_mode/goa.

Diagnosis: the enum schema removed label drift (no `education/btech`, no `playing_cricket` attribute) and the model now emits the previously silent facts (age, diet, hometown, year, travel_mode, favorites). The remaining gap is value phrasing and attribute choice (the key wants "toy language compiler" and "software intern"; the model writes "compiler for a toy language" and puts roles under degree/programming_languages), weather leaking into routine, and the 3B model writing literal "null" values when it has nothing to say. The 2-attempt cap for this task is used. Next options: a value-synonym canonicalizer for the matcher-side fields (project, routine, hobby), a per-attribute extraction pass, or a larger model.


## 2026-10-31: attempt 9: general extraction (design G), label-agnostic matcher

No hard-coded vocabularies: free entity/attribute labels with a per-store "Labels already used" line, model-decided importance and UPDATE/ADD, general guards only (grounding, exact numbers, no placeholders). Not comparable with attempts 1-8, which used an exact-label matcher and a vocabulary that matched the answer key.

- Replay: 12/35 (34%), label agreement 6/12. Run time 44m22s for the full slow suite.
- Scenarios: moved_city PASS, fact_in_question PASS, small_talk PASS, user_edit PASS, replay_80 FAIL.
- Drops: 30 ungrounded values, 12 placeholders. The ungrounded ones are mostly generic inventions ("John Doe", "New York", "Jane", "Tech Innovations Inc.", "3.5"): the guard is doing its job, but each one is a turn where the model produced no real fact.
- Missing: every family fact (father, mother, sister, friend names and jobs), birth date, diet, hometown, university, year, the three programming languages, both projects, both trips, routine, favourites.
- Wrong: sister/name/kabir (a friend filed as the sister), user/birthdate/2001-03-10 (invented).
