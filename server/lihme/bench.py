from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from lihme.runtime.base import ChatMessage, ModelRuntime

MACHINE = "i7-1165G7 (4 cores / 8 threads), 15.6 GB RAM, no GPU, Windows 11"
HEADER = (
    "| date | runtime | model | n_threads | prompt tokens | prefill tok/s | gen tok/s | TTFT s |\n"
    "|---|---|---|---|---|---|---|---|\n"
)
INTRO = (
    "# CPU performance baseline\n\n"
    f"Rows are appended by `lihme bench`. Machine: {MACHINE}. Prefill tok/s is prompt "
    "tokens over time-to-first-token; gen tok/s is streamed chunks after the first over "
    "the remaining time.\n\n"
)


@dataclass(frozen=True)
class BenchResult:
    prefill_tps: float
    gen_tps: float
    ttft_s: float


def _prompt(runtime: ModelRuntime, target: int) -> str:
    # ponytail: linear shrink from a word-count guess; fine for one-off benchmarking
    words = ["memory"] * max(1, target)
    while len(words) > 1 and runtime.count_tokens(" ".join(words)) > target:
        words.pop()
    return " ".join(words)


def run_bench(
    runtime: ModelRuntime, prompt_tokens: int = 1000, gen_tokens: int = 128
) -> BenchResult:
    """Measure TTFT, prefill and generation speed via stream_chat.

    Each streamed chunk is treated as one token (true for llama-cpp), so gen_tps is
    (chunks after the first) / (time after the first chunk).
    """
    msgs = [ChatMessage("user", _prompt(runtime, prompt_tokens))]
    start = time.perf_counter()
    first = last = start
    chunks = 0
    for _ in runtime.stream_chat(msgs, max_tokens=gen_tokens, temperature=0.0):
        last = time.perf_counter()
        if chunks == 0:
            first = last
        chunks += 1
    ttft = max(first - start, 1e-9)
    rest = max(last - first, 1e-9)
    return BenchResult(
        prefill_tps=prompt_tokens / ttft,
        gen_tps=max(chunks - 1, 0) / rest,
        ttft_s=ttft,
    )


def default_out() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "docs").is_dir():
            return parent / "docs" / "perf.md"
    raise FileNotFoundError("no docs/ directory found above the package; pass --out")


def append_row(
    out: Path, res: BenchResult, *, runtime: str, model: str, n_threads: int, prompt_tokens: int
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    row = (
        f"| {date.today().isoformat()} | {runtime} | {model} | {n_threads} | {prompt_tokens} "
        f"| {res.prefill_tps:.1f} | {res.gen_tps:.2f} | {res.ttft_s:.2f} |\n"
    )
    if not out.exists() or out.stat().st_size == 0:
        out.write_text(INTRO + HEADER + row, encoding="utf-8")
    else:
        with out.open("a", encoding="utf-8") as fh:
            fh.write(row)
