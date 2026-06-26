"""Run combined rules + ML moderation on a CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.moderate import moderate
from src.run_rules import load_listings

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "samples" / "listings_sample.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Moderate listings (rules + ML).")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--rules-only", action="store_true")
    args = parser.parse_args()

    rows = load_listings(args.input)
    print(f"Moderating {len(rows)} listings (rules + ML)\n")

    correct = 0
    total = 0

    for row in rows:
        result = moderate(
            row.get("title", ""),
            row.get("description", ""),
            use_ml=not args.rules_only,
        )
        expected = row.get("label", "")

        if args.json:
            print(json.dumps({"title": row.get("title"), "expected": expected, **result.to_dict()}, indent=2))
            continue

        mark = ""
        if expected:
            total += 1
            if result.label == expected:
                correct += 1
                mark = "OK"
            else:
                mark = f"MISS (expected {expected})"
        print(f"Title: {row.get('title', '')[:70]}")
        print(f"  decision={result.decision}  label={result.label}  confidence={result.confidence}")
        print(f"  reason: {result.reason}")
        if mark:
            print(f"  [{mark}]")
        print()

    if total:
        print(f"Label match: {correct}/{total} ({100 * correct / total:.1f}%)")


if __name__ == "__main__":
    main()
