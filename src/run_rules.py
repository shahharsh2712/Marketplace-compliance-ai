"""
Run the rule engine on a CSV file.

Usage (from repo root):
  python -m src.run_rules
  python -m src.run_rules --input data/samples/listings_sample.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.rules import moderate_listing

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "samples" / "listings_sample.csv"


def _normalize_row(row: dict[str, str]) -> dict[str, str]:
    """Handle BOM / accidental '@title' headers from spreadsheets."""
    out: dict[str, str] = {}
    for key, value in row.items():
        clean = (key or "").strip().lstrip("\ufeff@").lower()
        out[clean] = value
    return out


def load_listings(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return [_normalize_row(row) for row in reader]


def evaluate(rows: list[dict[str, str]]) -> tuple[int, int]:
    """Return (correct, total) when ground-truth label column exists."""
    correct = 0
    total = 0
    for row in rows:
        expected = (row.get("label") or "").strip()
        if not expected:
            continue
        result = moderate_listing(
            row.get("title", ""),
            row.get("description", ""),
        )
        total += 1
        if result.label == expected:
            correct += 1
    return correct, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rule engine on listings CSV.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json", action="store_true", help="Print full JSON per row")
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"File not found: {args.input}")

    rows = load_listings(args.input)
    print(f"Moderating {len(rows)} listings from {args.input}\n")

    for row in rows:
        title = row.get("title", "")
        description = row.get("description", "")
        expected = row.get("label", "")
        result = moderate_listing(title, description)

        if args.json:
            payload = {
                "title": title,
                "expected_label": expected,
                **result.to_dict(),
            }
            print(json.dumps(payload, indent=2))
            continue

        status = ""
        if expected:
            mark = "OK" if result.label == expected else "MISS"
            status = f"  [{mark} expected={expected}]"

        print(f"Title: {title[:70]}")
        print(f"  decision={result.decision}  label={result.label}  confidence={result.confidence}")
        print(f"  reason: {result.reason}{status}")
        if result.all_matches and len(result.all_matches) > 1:
            others = [m.label for m in result.all_matches if m.label != result.label]
            print(f"  also matched: {', '.join(others)}")
        print()

    correct, total = evaluate(rows)
    if total:
        pct = 100 * correct / total
        print(f"Accuracy vs label column: {correct}/{total} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
