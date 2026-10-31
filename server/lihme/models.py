from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

# repo, files; a split GGUF lists every part and llama.cpp loads it from the first
DEFAULT_MODELS: dict[str, tuple[str, tuple[str, ...]]] = {
    "chat": ("Qwen/Qwen2.5-7B-Instruct-GGUF", ("qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
                                               "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf")),
    "embed": ("nomic-ai/nomic-embed-text-v1.5-GGUF", ("nomic-embed-text-v1.5.Q8_0.gguf",)),
}


def fetch_models(dest: Path, which: Iterable[str]) -> dict[str, Path]:
    """Download the named default models into dest (one-time network use)."""
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name in which:
        if name not in DEFAULT_MODELS:
            raise ValueError(f"unknown model: {name!r}")
        repo, files = DEFAULT_MODELS[name]
        paths = [Path(hf_hub_download(repo, f, local_dir=dest)) for f in files]
        out[name] = paths[0]
    return out
