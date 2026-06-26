"""
Export random catalog rows for manual labeling.

Usage:
  python scripts/export_labeling_batch.py --n 50
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "processed" / "catalog_sample_10k.csv"
DEFAULT_OUTPUT = REPO_ROOT / "data" / "processed" / "labeling_batch.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export rows for manual labeling.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Input not found: {args.input}")

    with args.input.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    random.Random(args.seed).shuffle(rows)
    sample = rows[: args.n]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["title", "description", "category", "label"]
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sample:
            writer.writerow(
                {
                    "title": row.get("title", ""),
                    "description": row.get("description", ""),
                    "category": row.get("category", ""),
                    "label": "",
                }
            )

    print(f"Wrote {len(sample)} rows -> {args.output}")
    print("Fill the 'label' column using docs/POLICY_TAXONOMY.md, then save as listings_labeled.csv")


if __name__ == "__main__":
    main()
