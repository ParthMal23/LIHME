"""Question eval: ask each seed question through the chat API and check the reply."""

import statistics
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from lihme.bench import MACHINE
from lihme.store.db import connect
from lihme.store.turns import delete_session

INTRO = (
    "# Question eval\n\n"
    f"Machine: {MACHINE}. Model: Qwen2.5-3B-Instruct Q4_K_M via llama.cpp, temperature 0. "
    "Method: `lihme eval` loads the fictional Aarav seed straight into a temporary database "
    "and sends each of the 25 questions in `seed/aarav/questions.json` as its own session through "
    "`/v1/chat/completions`. A reply is correct if it contains any `expected_any` string "
    "(case-insensitive). Recall time is the retrieval step alone, taken from the recall layer. "
    "Exit check: at least 20/25 correct and recall p95 under 150 ms.\n"
)


@dataclass(frozen=True)
class EvalReport:
    correct: int
    total: int
    failures: tuple[str, ...]
    recall_p50_ms: float
    recall_p95_ms: float
    failed_replies: tuple[tuple[str, str], ...] = ()  # (question, reply) for each failure


def _p95(xs: list[float]) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.95 * len(s)))] if s else 0.0


def _forget_eval_sessions(db_path: Path) -> None:
    """Drop the question and reply turns so later questions cannot recall them."""
    conn = connect(db_path)
    try:
        for (sid,) in conn.execute("SELECT id FROM sessions WHERE key NOT LIKE 'seed-%'").fetchall():
            delete_session(conn, sid)
    finally:
        conn.close()


def run_questions(app_client, questions: Sequence[dict]) -> EvalReport:
    timings: list[float] = []
    state = app_client.app.state.lihme
    state.on_recall = timings.append
    failed: list[tuple[str, str]] = []
    try:
        for q in questions:
            r = app_client.post(
                "/v1/chat/completions",
                json={"model": "lihme", "temperature": 0, "stream": False,
                      "messages": [{"role": "user", "content": q["question"]}]},
                headers={"X-LIHME-Session": f"eval-{uuid.uuid4().hex}"},
            )
            reply = r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else f"HTTP {r.status_code}"
            if not any(e.lower() in reply.lower() for e in q["expected_any"]):
                failed.append((q["question"], reply))
            _forget_eval_sessions(state.db_path)
    finally:
        state.on_recall = None
    return EvalReport(len(questions) - len(failed), len(questions), tuple(f[0] for f in failed),
                      statistics.median(timings) if timings else 0.0, _p95(timings), tuple(failed))


def append_report(path: Path, report: EvalReport, note: str) -> None:
    """Append one run section to the eval log, writing the intro first if the file is new."""
    cell = lambda t: " ".join(t.split())[:200].replace("|", "/")  # noqa: E731
    lines = [f"\n## {date.today().isoformat()}: {note}\n",
             f"- Score: {report.correct}/{report.total}",
             f"- Recall: p50 {report.recall_p50_ms:.1f} ms, p95 {report.recall_p95_ms:.1f} ms\n"]
    if report.failed_replies:
        lines += ["| question | reply excerpt |", "|---|---|"]
        lines += [f"| {cell(q)} | {cell(r)} |" for q, r in report.failed_replies]
    head = "" if path.exists() else INTRO
    with path.open("a", encoding="utf-8") as f:
        f.write(head + "\n".join(lines) + "\n")
