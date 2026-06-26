"""Human review queue logic (low confidence / suspicious / disagreement)."""

from __future__ import annotations

from src.moderate import CombinedModeration


def needs_human_review(
    result: CombinedModeration,
    *,
    confidence_threshold: float = 0.75,
) -> bool:
    """
    Flag listings for human moderators.

    - suspicious decisions
    - low confidence
    - rules vs ML label mismatch (when both ran)
    """
    if result.decision == "suspicious":
        return True
    if result.confidence < confidence_threshold:
        return True

    if result.rules and result.ml:
        rules_label = result.rules.label
        ml_label = result.ml.label
        if rules_label == "safe" and ml_label != "safe":
            return True
        if rules_label != "safe" and ml_label != rules_label:
            return True

    return False
