from pathlib import Path

import pytest

from lihme.config import Settings, load_settings


@pytest.fixture(autouse=True)
def _safe_db(tmp_path, monkeypatch):
    """Point LIHME_DB at a temp file; fail if a test resolves under ~/.lihme."""
    monkeypatch.setenv("LIHME_DB", str(tmp_path / "safety.db"))
    monkeypatch.delenv("LIHME_CONFIG", raising=False)
    monkeypatch.delenv("LIHME_DATA_DIR", raising=False)
    monkeypatch.delenv("LIHME_RUNTIME", raising=False)
    yield
    real = (Path.home() / ".lihme").resolve()
    resolved = load_settings().db_path.resolve()
    assert not resolved.is_relative_to(real), f"test touches real data dir: {resolved}"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path,
        db_path=tmp_path / "lihme.db",
        chat_model_path=tmp_path / "chat.gguf",
        embed_model_path=tmp_path / "embed.gguf",
        runtime="fake",
    )


@pytest.fixture
def seeded_settings(settings) -> Settings:
    """Settings whose database holds the fictional Aarav seed (fake embeddings)."""
    from functools import partial

    from lihme.runtime.fake import FakeRuntime
    from lihme.seed import default_seed_dir, load_seed_direct
    from lihme.store.db import connect, migrate

    conn = connect(settings.db_path)
    migrate(conn, None)
    load_seed_direct(conn, partial(FakeRuntime().embed, kind="document"), default_seed_dir())
    conn.close()
    return settings
