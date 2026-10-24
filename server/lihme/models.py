from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "chat": ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf"),
    "embed": ("nomic-ai/nomic-embed-text-v1.5-GGUF", "nomic-embed-text-v1.5.Q8_0.gguf"),
}


def fetch_models(dest: Path, which: Iterable[str]) -> dict[str, Path]:
    """Download the named default models into dest (one-time network use)."""
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name in which:
        if name not in DEFAULT_MODELS:
            raise ValueError(f"unknown model: {name!r}")
        repo, filename = DEFAULT_MODELS[name]
        out[name] = Path(hf_hub_download(repo, filename, local_dir=dest))
    return out
