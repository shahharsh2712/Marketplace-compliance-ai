"""Tests for the rule engine against the sample listings."""

import csv
import unittest
from pathlib import Path

from src.rules import moderate_listing

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = REPO_ROOT / "data" / "samples" / "listings_sample.csv"


class TestRulesOnSample(unittest.TestCase):
    def test_sample_listings_match_expected_labels(self) -> None:
        with SAMPLE_CSV.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

        mismatches = []
        for row in rows:
            title = row.get("title") or row.get("@title", "")
            expected = row["label"]
            result = moderate_listing(title, row.get("description", ""))
            if result.label != expected:
                mismatches.append(
                    f"{row['title'][:50]!r}: expected {expected}, got {result.label}"
                )

        self.assertEqual(mismatches, [], "\n".join(mismatches))

    def test_safe_listing_allowed(self) -> None:
        result = moderate_listing(
            "Nike Air Max Running Shoes",
            "Original running shoes size 10 mens",
        )
        self.assertEqual(result.decision, "allowed")
        self.assertEqual(result.label, "safe")


if __name__ == "__main__":
    unittest.main()
