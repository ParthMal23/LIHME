CREATE TABLE schema_version (version INTEGER NOT NULL);

CREATE TABLE profile_versions (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    fact_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
);

CREATE TABLE sessions (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    client TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
    last_seen_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
    profile_version_id INTEGER REFERENCES profile_versions(id),
    consolidated_through_turn_id INTEGER,
    logged_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE turns (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
    tokens INTEGER,
    redacted INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'chat' CHECK (source IN ('chat', 'mcp', 'seed'))
);
CREATE INDEX idx_turns_session ON turns(session_id, id);

CREATE TABLE topics (
    id INTEGER PRIMARY KEY,
    parent_id INTEGER REFERENCES topics(id),
    label TEXT NOT NULL,
    summary TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
);

CREATE TABLE facts (
    id INTEGER PRIMARY KEY,
    entity TEXT NOT NULL,
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    value_type TEXT NOT NULL DEFAULT 'text',
    statement TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'retired', 'deleted')),
    valid_from TEXT,
    valid_to TEXT,
    supersedes_id INTEGER REFERENCES facts(id),
    topic_id INTEGER REFERENCES topics(id),
    created_by TEXT NOT NULL CHECK (created_by IN ('consolidator', 'user', 'import', 'mcp')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
    last_recalled_at TEXT
);
CREATE INDEX idx_facts_status ON facts(status);
CREATE INDEX idx_facts_entity_attr ON facts(entity, attribute, status);

CREATE TABLE fact_sources (
    fact_id INTEGER NOT NULL REFERENCES facts(id),
    turn_id INTEGER NOT NULL REFERENCES turns(id),
    PRIMARY KEY (fact_id, turn_id)
);

CREATE TABLE kv_cache (
    id INTEGER PRIMARY KEY,
    profile_version_id INTEGER NOT NULL REFERENCES profile_versions(id),
    model_id TEXT NOT NULL,
    path TEXT NOT NULL,
    n_tokens INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
);

CREATE TABLE kv_chunks (
    id INTEGER PRIMARY KEY,
    fact_id INTEGER NOT NULL REFERENCES facts(id),
    model_id TEXT NOT NULL,
    path TEXT NOT NULL,
    n_tokens INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
);

CREATE TABLE embeddings_meta (
    table_name TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    dims INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
);
INSERT INTO embeddings_meta(table_name, model_id, dims) VALUES ('fact_vec', 'unset', 768);
INSERT INTO embeddings_meta(table_name, model_id, dims) VALUES ('turn_vec', 'unset', 768);

CREATE TABLE suggestions (
    id INTEGER PRIMARY KEY,
    fact_id INTEGER REFERENCES facts(id),
    candidate_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'accepted', 'rejected')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
);

CREATE TABLE activity_log (
    id INTEGER PRIMARY KEY,
    at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now')),
    kind TEXT NOT NULL,
    detail_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE consolidation_candidates (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    through_turn_id INTEGER NOT NULL,
    candidate_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'done', 'skipped')),
    detail TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%f', 'now'))
);

CREATE VIRTUAL TABLE facts_fts USING fts5(
    statement, entity, attribute, value, content='facts', content_rowid='id'
);
CREATE VIRTUAL TABLE turns_fts USING fts5(content, content='turns', content_rowid='id');

CREATE TRIGGER facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts(rowid, statement, entity, attribute, value)
    VALUES (new.id, new.statement, new.entity, new.attribute, new.value);
END;
CREATE TRIGGER facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, statement, entity, attribute, value)
    VALUES ('delete', old.id, old.statement, old.entity, old.attribute, old.value);
END;
CREATE TRIGGER facts_au AFTER UPDATE ON facts BEGIN
    INSERT INTO facts_fts(facts_fts, rowid, statement, entity, attribute, value)
    VALUES ('delete', old.id, old.statement, old.entity, old.attribute, old.value);
    INSERT INTO facts_fts(rowid, statement, entity, attribute, value)
    VALUES (new.id, new.statement, new.entity, new.attribute, new.value);
END;

CREATE TRIGGER turns_ai AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER turns_ad AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER turns_au AFTER UPDATE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, content) VALUES ('delete', old.id, old.content);
    INSERT INTO turns_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE VIRTUAL TABLE fact_vec USING vec0(fact_id INTEGER PRIMARY KEY, embedding FLOAT[768]);
CREATE VIRTUAL TABLE turn_vec USING vec0(turn_id INTEGER PRIMARY KEY, embedding FLOAT[768]);
