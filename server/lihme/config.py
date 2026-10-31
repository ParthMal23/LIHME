from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

DEFAULT_EXTRACT_MAX_TURN_TOKENS = 1500


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    db_path: Path
    chat_model_path: Path
    embed_model_path: Path
    runtime: Literal["llamacpp", "ollama", "fake"]
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    host: str = "127.0.0.1"
    port: int = 11435
    n_ctx: int = 4096
    n_threads: int = 8
    max_reply_tokens: int = 512
    idle_seconds: int = 120
    recall_max_facts: int = 8
    recall_max_turns: int = 3
    recall_token_budget: int = 600
    profile_token_budget: int = 500
    extract_max_turn_tokens: int = DEFAULT_EXTRACT_MAX_TURN_TOKENS
    backups_keep: int = 10
    kv_cache_keep: int = 3
    redact_sources_on_delete: bool = True


_PATH_FIELDS = ("data_dir", "db_path", "chat_model_path", "embed_model_path")


def load_settings(
    config_path: Path | None = None, env: Mapping[str, str] | None = None
) -> Settings:
    env = os.environ if env is None else env
    cfg_file = config_path or (Path(env["LIHME_CONFIG"]) if env.get("LIHME_CONFIG") else None)
    raw: dict = {}
    if cfg_file is not None:
        raw = tomllib.loads(Path(cfg_file).read_text(encoding="utf-8"))
    unknown = set(raw) - {f.name for f in fields(Settings)}
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    if env.get("LIHME_DATA_DIR"):
        raw["data_dir"] = env["LIHME_DATA_DIR"]
    if env.get("LIHME_DB"):
        raw["db_path"] = env["LIHME_DB"]
    if env.get("LIHME_RUNTIME"):
        raw["runtime"] = env["LIHME_RUNTIME"]

    data_dir = Path(raw.get("data_dir", "~/.lihme")).expanduser()
    raw["data_dir"] = data_dir
    raw.setdefault("db_path", data_dir / "lihme.db")
    raw.setdefault("chat_model_path", data_dir / "models" / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf")
    raw.setdefault("embed_model_path", data_dir / "models" / "nomic-embed-text-v1.5.Q8_0.gguf")
    raw.setdefault("runtime", "llamacpp")
    for name in _PATH_FIELDS:
        raw[name] = Path(raw[name]).expanduser()
    if raw["runtime"] not in ("llamacpp", "ollama", "fake"):
        raise ValueError(f"invalid runtime: {raw['runtime']!r}")
    return Settings(**raw)
