from pathlib import Path

from lihme.config import load_settings


def test_defaults(settings):
    assert settings.port == 11435
    assert settings.idle_seconds == 120
    assert settings.recall_max_facts == 8
    assert settings.recall_max_turns == 3
    assert settings.recall_token_budget == 600
    assert settings.profile_token_budget == 500
    assert settings.backups_keep == 10


def test_default_paths(tmp_path):
    s = load_settings(env={"LIHME_DATA_DIR": str(tmp_path)})
    assert s.data_dir == tmp_path
    assert s.db_path == tmp_path / "lihme.db"


def test_env_overrides_toml(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("port = 9000\n", encoding="utf-8")
    db = tmp_path / "x.db"
    s = load_settings(cfg, env={"LIHME_DB": str(db)})
    assert s.port == 9000
    assert s.db_path == Path(db)
