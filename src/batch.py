"""Batch moderation over many listings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.moderate import CombinedModeration, moderate
from src.review_queue import needs_human_review
from src.run_rules import load_listings


def _row_title_description(row: dict) -> tuple[str, str]:
    title = row.get("title") or row.get("Title") or ""
    description = row.get("description") or row.get("Description") or ""
    return str(title), str(description)


def moderate_row(
    row: dict,
    *,
    use_ml: bool = True,
    confidence_threshold: float = 0.75,
) -> dict:
    title, description = _row_title_description(row)
    result = moderate(title, description, use_ml=use_ml)

    out = {
        "title": title,
        "description": description,
        "decision": result.decision,
        "label": result.label,
        "confidence": result.confidence,
        "reason": result.reason,
        "sources": ",".join(result.sources),
        "needs_review": needs_human_review(
            result, confidence_threshold=confidence_threshold
        ),
    }
    if row.get("category"):
        out["category"] = row["category"]
    if row.get("listing_id"):
        out["listing_id"] = row["listing_id"]
    if row.get("label"):
        out["expected_label"] = row["label"]
        out["label_correct"] = result.label == row["label"]
    return out


def moderate_dataframe(
    df: pd.DataFrame,
    *,
    use_ml: bool = True,
    confidence_threshold: float = 0.75,
) -> pd.DataFrame:
    rows = df.to_dict(orient="records")
    results = [
        moderate_row(r, use_ml=use_ml, confidence_threshold=confidence_threshold)
        for r in rows
    ]
    return pd.DataFrame(results)


def load_listings_dataframe(path: Path) -> pd.DataFrame:
    return pd.DataFrame(load_listings(path))
