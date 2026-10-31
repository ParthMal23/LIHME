from lihme.recall.fts import build_fts_query


def test_ascii_query_unchanged():
    assert build_fts_query("What is my favourite food", past=False) == '"favourite" OR "food"'


def test_unicode_query_tokens_kept():
    assert build_fts_query("Zoë in São Paulo", past=False) == '"zoë" OR "são" OR "paulo"'
    assert build_fts_query("पुणे", past=False) == '"पुणे"'
