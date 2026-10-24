from __future__ import annotations

import math
from collections.abc import Sequence

from lihme.runtime.base import JsonOutputError


def _normalise(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _check_schema(obj, schema: dict) -> None:
    """Minimal check: object type, required keys, enum membership."""
    if not isinstance(obj, dict):
        raise JsonOutputError("output is not a JSON object")
    missing = [k for k in schema.get("required", []) if k not in obj]
    if missing:
        raise JsonOutputError(f"missing required keys: {missing}")
    for key, sub in schema.get("properties", {}).items():
        if key in obj and "enum" in sub and obj[key] not in sub["enum"]:
            raise JsonOutputError(f"{key}={obj[key]!r} not in {sub['enum']}")
