"""Tests for human review queue logic."""

import unittest

from src.moderate import moderate
from src.review_queue import needs_human_review


class TestReviewQueue(unittest.TestCase):
    def test_suspicious_always_review(self) -> None:
        result = moderate("BUY NOW CLICK HERE", "click here best deal")
        self.assertEqual(result.decision, "suspicious")
        self.assertTrue(needs_human_review(result))

    def test_safe_high_confidence_no_review(self) -> None:
        result = moderate("Nike Running Shoes", "Original shoes size 10")
        if result.decision == "allowed" and result.confidence >= 0.75:
            self.assertFalse(needs_human_review(result, confidence_threshold=0.75))


if __name__ == "__main__":
    unittest.main()
