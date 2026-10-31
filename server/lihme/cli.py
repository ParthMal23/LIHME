from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lihme.config import load_settings

COMMANDS = (
    "serve", "seed", "consolidate", "eval", "bench",
    "backup", "restore", "export", "import", "fetch-models", "monitor",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lihme")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        if name == "fetch-models":
            p.add_argument("--which", nargs="+", choices=("chat", "embed"),
                           default=["chat", "embed"])
        if name == "seed":
            p.add_argument("--direct", action="store_true")
            p.add_argument("--replay", action="store_true")
            p.add_argument("--seed-dir", type=Path)
        if name == "eval":
            p.add_argument("--seed-dir", type=Path)
            p.add_argument("--note", default="baseline")
            p.add_argument("--out", type=Path)
        if name == "monitor":
            p.add_argument("--port", type=int, default=11436)
            p.add_argument("--ledger", type=Path)
        if name == "restore":
            p.add_argument("path", type=Path)
        if name == "bench":
            p.add_argument("--runtime", choices=("llamacpp", "ollama"))
            p.add_argument("--prompt-tokens", type=int, default=1000)
            p.add_argument("--gen-tokens", type=int, default=128)
            p.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "fetch-models":
        from lihme.models import fetch_models

        for name, path in fetch_models(load_settings().data_dir / "models", args.which).items():
            print(f"{name}: {path}")
        return 0
    if args.command == "monitor":
        from lihme.monitor import DEFAULT_LEDGER, serve

        serve(args.port, args.ledger or DEFAULT_LEDGER)
        return 0
    if args.command == "bench":
        from dataclasses import replace

        from lihme.bench import append_row, default_out, run_bench
        from lihme.runtime import make_runtime

        settings = load_settings()
        if args.runtime:
            settings = replace(settings, runtime=args.runtime)
        runtime = make_runtime(settings)
        res = run_bench(runtime, args.prompt_tokens, args.gen_tokens)
        out = args.out or default_out()
        append_row(out, res, runtime=settings.runtime, model=runtime.model_id,
                   n_threads=settings.n_threads, prompt_tokens=args.prompt_tokens)
        print(f"{res} -> {out}")
        return 0
    if args.command in ("backup", "restore"):
        from lihme.store.backup import backup, restore

        settings = load_settings()
        try:
            if args.command == "backup":
                print(backup(settings.db_path, settings.data_dir / "backups", settings.backups_keep))
            else:
                restore(args.path, settings.db_path, settings.data_dir / "serve.lock")
                print(f"restored {args.path} -> {settings.db_path}")
        except (RuntimeError, ValueError, OSError) as e:
            print(f"lihme {args.command}: {e}", file=sys.stderr)
            return 1
        return 0
    if args.command == "consolidate":
        from dataclasses import asdict

        from lihme.consolidate.worker import run_consolidation
        from lihme.runtime import make_runtime
        from lihme.runtime.gate import RuntimeGate

        from lihme.proc import pid_alive

        settings = load_settings()
        lock = settings.data_dir / "serve.lock"
        text = lock.read_text().strip() if lock.exists() else ""
        if pid_alive(int(text) if text.isdigit() else 0):
            print(f"lihme consolidate: server is running (pid {text}); it consolidates when idle. "
                  f"Stop it first, or remove {lock} if it is stale.", file=sys.stderr)
            return 1
        summary = run_consolidation(settings.db_path, make_runtime(settings), RuntimeGate(), settings)
        print(" ".join(f"{k}={v}" for k, v in asdict(summary).items()))
        return 0
    if args.command == "serve":
        import uvicorn

        from lihme.app import create_app

        settings = load_settings()
        uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
        return 0
    if args.command == "eval":
        import json
        import tempfile
        from dataclasses import replace
        from functools import partial

        from fastapi.testclient import TestClient

        from lihme.app import create_app
        from lihme.evaluate import append_report, run_questions
        from lihme.runtime import make_runtime
        from lihme.seed import default_seed_dir, load_seed_direct
        from lihme.store.db import connect, migrate

        seed_dir = args.seed_dir or default_seed_dir()
        base = load_settings()
        with tempfile.TemporaryDirectory(prefix="lihme-eval-") as tmp:
            settings = replace(base, data_dir=Path(tmp), db_path=Path(tmp) / "eval.db")
            runtime = make_runtime(settings)
            conn = connect(settings.db_path)
            migrate(conn, None)
            load_seed_direct(conn, partial(runtime.embed, kind="document"), seed_dir)
            conn.close()
            questions = json.loads((seed_dir / "questions.json").read_text(encoding="utf-8"))
            report = run_questions(TestClient(create_app(settings, runtime)), questions)
        out = args.out or Path(__file__).resolve().parents[2] / "docs" / "eval.md"
        append_report(out, report, args.note)
        print(f"{report.correct}/{report.total} p50 {report.recall_p50_ms:.1f} ms "
              f"p95 {report.recall_p95_ms:.1f} ms -> {out}")
        for q in report.failures:
            print("FAIL:", q)
        return 0
    if args.command == "seed" and args.direct:
        from functools import partial

        from lihme.runtime import make_runtime
        from lihme.seed import default_seed_dir, load_seed_direct
        from lihme.store.db import connect, migrate

        settings = load_settings()
        conn = connect(settings.db_path)
        migrate(conn, None)
        res = load_seed_direct(conn, partial(make_runtime(settings).embed, kind="document"),
                               args.seed_dir or default_seed_dir())
        print(f"seeded {res.sessions} sessions, {res.turns} turns, {res.facts} facts")
        return 0
    if args.command == "seed" and args.replay:
        from lihme.replay import replay_seed
        from lihme.runtime import make_runtime
        from lihme.runtime.gate import RuntimeGate
        from lihme.seed import default_seed_dir
        from lihme.store.db import connect, migrate

        settings = load_settings()
        conn = connect(settings.db_path)
        migrate(conn, None)
        conn.close()
        report = replay_seed(settings.db_path, make_runtime(settings), RuntimeGate(), settings,
                             args.seed_dir or default_seed_dir())
        print(report.format())
        return 0
    print(f"lihme {args.command}: not implemented")
    return 2


if __name__ == "__main__":
    sys.exit(main())
