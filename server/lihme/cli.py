from __future__ import annotations

import argparse
import sys

COMMANDS = (
    "serve", "seed", "consolidate", "eval", "bench",
    "backup", "restore", "export", "import", "fetch-models",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lihme")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        sub.add_parser(name)
    args = parser.parse_args(argv)
    print(f"lihme {args.command}: not implemented")
    return 2


if __name__ == "__main__":
    sys.exit(main())
