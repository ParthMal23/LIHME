"""25-query benchmark runner for LIHME domain-routing accuracy.

Run against a live server:
    python backend/tests/benchmark.py

Pass criterion per query: the select_domain step must return a selected[0]["label"]
that matches the expected_domain (case-insensitive).
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000"
TRACE_URL = f"{BASE_URL}/trace"
RESULTS_FILE = Path(__file__).parent / "BENCHMARK_RESULTS.md"

# 25 queries across 5 domains (5 each).
# Domain labels are taken directly from the production DB:
#   identity, education, work, preferences, lifestyle
QUERIES = [
    # --- identity (5) ---
    {"query": "what is my name", "expected_domain": "identity"},
    {"query": "how old am I", "expected_domain": "identity"},
    {"query": "when is my birthday", "expected_domain": "identity"},
    {"query": "where am I from", "expected_domain": "identity"},
    {"query": "what is my date of birth", "expected_domain": "identity"},

    # --- education (5) ---
    {"query": "what is my CGPA", "expected_domain": "education"},
    {"query": "what degree am I pursuing", "expected_domain": "education"},
    {"query": "which university do I attend", "expected_domain": "education"},
    {"query": "what year am I in college", "expected_domain": "education"},
    {"query": "what is my academic performance", "expected_domain": "education"},

    # --- work (5) ---
    {"query": "what programming languages do I know", "expected_domain": "work"},
    {"query": "what projects am I working on", "expected_domain": "work"},
    {"query": "what is my current project about", "expected_domain": "work"},
    {"query": "what tech skills do I have", "expected_domain": "work"},
    {"query": "what work experience do I have", "expected_domain": "work"},

    # --- preferences (5) ---
    {"query": "what is my favorite food", "expected_domain": "preferences"},
    {"query": "what kind of music do I like", "expected_domain": "preferences"},
    {"query": "what movies do I enjoy", "expected_domain": "preferences"},
    {"query": "what sports am I interested in", "expected_domain": "preferences"},
    {"query": "what do I like to eat", "expected_domain": "preferences"},

    # --- lifestyle (5) ---
    {"query": "what are my hobbies", "expected_domain": "lifestyle"},
    {"query": "how do I usually travel", "expected_domain": "lifestyle"},
    {"query": "what is my daily routine", "expected_domain": "lifestyle"},
    {"query": "what places have I visited", "expected_domain": "lifestyle"},
    {"query": "what activities do I do in my free time", "expected_domain": "lifestyle"},
]


def run_benchmark() -> tuple:
    """Run all 25 queries. Returns (passed, failed, details)."""
    passed = 0
    failed = 0
    details = []

    for i, entry in enumerate(QUERIES, 1):
        query = entry["query"]
        expected = entry["expected_domain"].lower()
        try:
            resp = requests.post(TRACE_URL, json={"query": query}, timeout=120)
            resp.raise_for_status()
            data = resp.json()

            # Find the select_domain step
            actual_domain = None
            for step in data.get("steps", []):
                if step.get("action") == "select_domain" and step.get("selected"):
                    actual_domain = step["selected"][0]["label"].lower()
                    break

            match = actual_domain == expected if actual_domain else False
            status = "PASS" if match else "FAIL"
            if match:
                passed += 1
            else:
                failed += 1

            details.append({
                "index": i,
                "query": query,
                "expected": expected,
                "actual": actual_domain or "(none)",
                "status": status,
                "route": data.get("route", "unknown"),
            })

            print(f"  [{status}] {i:2d}. {query}")
            if not match:
                print(f"        expected={expected}, actual={actual_domain or '(none)'}")

        except Exception as e:
            failed += 1
            details.append({
                "index": i,
                "query": query,
                "expected": expected,
                "actual": f"ERROR: {e}",
                "status": "FAIL",
                "route": "error",
            })
            print(f"  [FAIL] {i:2d}. {query} -- ERROR: {e}")

    return passed, failed, details


def append_results(passed: int, failed: int, details: list) -> None:
    """Append run results to BENCHMARK_RESULTS.md."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total = passed + failed

    pct = (100 * passed // total) if total > 0 else 0
    lines = [
        f"\n## Run: {timestamp}\n",
        f"**Result: {passed}/{total} passed ({pct}%)**\n",
    ]

    failing = [d for d in details if d["status"] == "FAIL"]
    if failing:
        lines.append("\n### Failing queries\n")
        for d in failing:
            lines.append(
                f"- Q{d['index']}: \"{d['query']}\" -- "
                f"expected={d['expected']}, actual={d['actual']}, route={d['route']}\n"
            )

    lines.append("\n---\n")

    # Create file with header if it doesn't exist
    if not RESULTS_FILE.exists():
        RESULTS_FILE.write_text(
            "# Benchmark Results\n\nDomain-match accuracy log for LIHME retrieval benchmark.\n\n---\n"
        )

    with open(RESULTS_FILE, "a") as f:
        f.writelines(lines)

    print(f"\nResults appended to {RESULTS_FILE}")


if __name__ == "__main__":
    # Check server is running
    try:
        requests.get(BASE_URL, timeout=5)
    except requests.ConnectionError:
        print("ERROR: Server not running at", BASE_URL)
        print("Start with: cd backend && uvicorn app.main:app --port 8000")
        sys.exit(1)

    print(f"Running {len(QUERIES)} benchmark queries against {TRACE_URL}\n")
    passed, failed, details = run_benchmark()
    total = passed + failed
    print(f"\n{'=' * 50}")
    print(f"RESULT: {passed}/{total} passed ({100 * passed // total}%)")
    print(f"{'=' * 50}")

    append_results(passed, failed, details)

    sys.exit(0 if failed == 0 else 1)
