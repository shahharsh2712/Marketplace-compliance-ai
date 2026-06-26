"""
Combined moderation: rules + ML with explainable JSON output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.predict import MLPrediction, predict_listing
from src.rules import ModerationResult, moderate_listing

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "listing_classifier.joblib"


@dataclass
class CombinedModeration:
    decision: str
    label: str
    confidence: float
    reason: str
    sources: list[str] = field(default_factory=list)
    rules: ModerationResult | None = None
    ml: MLPrediction | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.rules:
            data["rules"] = self.rules.to_dict()
        if self.ml:
            data["ml"] = self.ml.to_dict()
        return data


def moderate(
    title: str,
    description: str = "",
    *,
    use_ml: bool = True,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> CombinedModeration:
    rules_result = moderate_listing(title, description)

    ml_result: MLPrediction | None = None
    if use_ml and model_path.is_file():
        try:
            ml_result = predict_listing(title, description, model_path=model_path)
        except Exception:
            ml_result = None

    # Rules override when they find a clear prohibited/suspicious hit
    if rules_result.label != "safe":
        return CombinedModeration(
            decision=rules_result.decision,
            label=rules_result.label,
            confidence=rules_result.confidence,
            reason=rules_result.reason,
            sources=["rules"] + (["ml"] if ml_result else []),
            rules=rules_result,
            ml=ml_result,
        )

    if ml_result:
        terms = ", ".join(ml_result.top_terms[:3])
        reason = f"ML predicted '{ml_result.label}' (confidence {ml_result.confidence})"
        if terms:
            reason += f"; top terms: {terms}"
        return CombinedModeration(
            decision=ml_result.decision,
            label=ml_result.label,
            confidence=ml_result.confidence,
            reason=reason,
            sources=["ml"],
            rules=rules_result,
            ml=ml_result,
        )

    return CombinedModeration(
        decision=rules_result.decision,
        label=rules_result.label,
        confidence=rules_result.confidence,
        reason=rules_result.reason,
        sources=["rules"],
        rules=rules_result,
        ml=None,
    )
