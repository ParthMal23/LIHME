-- Stem FTS tokens (project/projects, play/plays). Touches only the FTS tables, never vec0.
DROP TRIGGER facts_ai;
DROP TRIGGER facts_ad;
DROP TRIGGER facts_au;
DROP TRIGGER turns_ai;
DROP TRIGGER turns_ad;
DROP TRIGGER turns_au;
DROP TABLE facts_fts;
DROP TABLE turns_fts;

CREATE VIRTUAL TABLE facts_fts USING fts5(
    statement, entity, attribute, value, content='facts', content_rowid='id',
    tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE turns_fts USING fts5(
    content, content='turns', content_rowid='id', tokenize='porter unicode61'
);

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

INSERT INTO facts_fts(facts_fts) VALUES('rebuild');
INSERT INTO turns_fts(turns_fts) VALUES('rebuild');
