"""Load and prepare labeled listing data for training."""

from __future__ import annotations

import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELED_PATHS = [
    REPO_ROOT / "data" / "samples" / "listings_sample.csv",
    REPO_ROOT / "data" / "processed" / "listings_labeled.csv",
]


def _normalize_row(row: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in row.items():
        clean = (key or "").strip().lstrip("\ufeff@").lower()
        out[clean] = (value or "").strip()
    return out


def combine_text(title: str, description: str = "") -> str:
    parts = [(title or "").strip(), (description or "").strip()]
    return " ".join(p for p in parts if p)


def load_labeled_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for raw in reader:
            row = _normalize_row(raw)
            title = row.get("title", "")
            label = row.get("label", "")
            if not label:
                continue
            rows.append(
                {
                    "title": title,
                    "description": row.get("description", ""),
                    "category": row.get("category", ""),
                    "label": label,
                    "text": combine_text(title, row.get("description", "")),
                }
            )
        return rows


def load_labeled_dataset(paths: list[Path] | None = None) -> list[dict[str, str]]:
    """Load and dedupe labeled rows from one or more CSV files."""
    if paths is None:
        paths = DEFAULT_LABELED_PATHS

    seen: set[tuple[str, str, str]] = set()
    combined: list[dict[str, str]] = []

    for path in paths:
        for row in load_labeled_csv(path):
            key = (row["title"].lower(), row["text"].lower(), row["label"])
            if key in seen:
                continue
            seen.add(key)
            combined.append(row)

    return combined
