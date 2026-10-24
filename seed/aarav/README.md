# Aarav seed persona

Aarav Mehta is a fictional third-year CS student at the fictional Northbridge University in Pune. All people, companies (Brightline Systems, Kestrel Labs) and projects are invented; nothing here refers to a real person.

- `sessions/01..06.json`: six conversations. Turn timestamps are `started_at + 2 minutes * index`, stored in UTC. Session 05 is weather-only chat.
- `answer_key.json`: the facts a perfect extractor would find. `source.turn_index` points at the user turn that states the fact. A `retired` entry and an `active` entry with the same entity and attribute are a change over time (city Indore to Pune, CGPA 8.1 to 8.4, internship Brightline Systems to Kestrel Labs).
- `questions.json`: 25 questions; a reply is correct if it contains any `expected_any` string (case-insensitive).

Conventions: `entity` is `user`, or one word for family and friends (`mother`, `father`, `sister`, `friend`). `attribute` is lowercase snake_case. `value` is short, lowercase except proper nouns, one value per fact; a multi-valued attribute (programming_languages, hobby, visited_place) gets one fact per value.

Extra canonical attribute: `diet`. Each answer-key entry has an `evidence` field: a short substring that appears verbatim (case-insensitive) in its source user turn; tests assert this and the loader ignores it.
