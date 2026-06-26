"""
Stream-sample rows from the large Amazon ML Challenge-style train.csv
without loading the full file into memory.

Usage (repo root):
  python scripts/sample_catalog.py --n 10000 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "raw" / "dataset" / "train.csv"
def default_output(n: int) -> Path:
    return REPO_ROOT / "data" / "processed" / f"catalog_sample_{n}.csv"


def clean_bullet_points(raw: str) -> str:
    """Flatten bracketed bullet lists into plain text."""
    if not raw:
        return ""
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    text = text.replace("|", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def combine_description(bullets: str, description: str) -> str:
    parts = [clean_bullet_points(bullets), (description or "").strip()]
    return " ".join(p for p in parts if p).strip()


def reservoir_sample(path: Path, n: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    reservoir: list[dict[str, str]] = []

    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            record = {
                "listing_id": row.get("PRODUCT_ID", ""),
                "title": (row.get("TITLE") or "").strip(),
                "description": combine_description(
                    row.get("BULLET_POINTS") or "",
                    row.get("DESCRIPTION") or "",
                ),
                "category": str(row.get("PRODUCT_TYPE_ID", "")),
                "product_length": row.get("PRODUCT_LENGTH", ""),
            }
            if not record["title"] and not record["description"]:
                continue

            if len(reservoir) < n:
                reservoir.append(record)
            else:
                j = rng.randint(0, i)
                if j < n:
                    reservoir[j] = record

    return reservoir


def main() -> None:
    parser = argparse.ArgumentParser(description="Reservoir-sample catalog CSV.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n", type=int, default=10_000, help="Sample size")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Input not found: {args.input}")

    if args.output is None:
        args.output = default_output(args.n)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = reservoir_sample(args.input, args.n, args.seed)

    fieldnames = ["listing_id", "title", "description", "category", "product_length"]
    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows):,} rows -> {args.output}")


if __name__ == "__main__":
    main()
