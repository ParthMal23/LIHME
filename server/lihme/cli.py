from __future__ import annotations

import argparse
import sys

from lihme.config import load_settings

COMMANDS = (
    "serve", "seed", "consolidate", "eval", "bench",
    "backup", "restore", "export", "import", "fetch-models",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lihme")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        if name == "fetch-models":
            p.add_argument("--which", nargs="+", choices=("chat", "embed"),
                           default=["chat", "embed"])
    args = parser.parse_args(argv)
    if args.command == "fetch-models":
        from lihme.models import fetch_models

        for name, path in fetch_models(load_settings().data_dir / "models", args.which).items():
            print(f"{name}: {path}")
        return 0
    print(f"lihme {args.command}: not implemented")
    return 2


if __name__ == "__main__":
    sys.exit(main())
