"""Run the trained ML classifier on listing text."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np

from src.preprocess import combine_text
from src.rules import LABEL_TO_DECISION

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "listing_classifier.joblib"


@dataclass
class MLPrediction:
    label: str
    decision: str
    confidence: float
    top_terms: list[str] = field(default_factory=list)
    source: str = "ml"

    def to_dict(self) -> dict:
        return asdict(self)


def _top_terms(pipeline, text: str, label: str, n: int = 5) -> list[str]:
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    classes = list(clf.classes_)
    if label not in classes:
        return []

    X = tfidf.transform([text])
    coef = clf.coef_[classes.index(label)]
    feature_names = np.array(tfidf.get_feature_names_out())
    row = X.toarray().ravel()
    scores = coef * row
    top_idx = scores.argsort()[-n:][::-1]
    terms = []
    for idx in top_idx:
        if scores[idx] > 0 and row[idx] > 0:
            terms.append(feature_names[idx])
    return terms


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run: python -m src.run_train"
        )
    return joblib.load(model_path)


def predict_text(text: str, model_path: Path = DEFAULT_MODEL_PATH) -> MLPrediction:
    bundle = load_model(model_path)
    pipeline = bundle["pipeline"]

    proba = pipeline.predict_proba([text])[0]
    classes = pipeline.classes_
    best_idx = int(proba.argmax())
    label = classes[best_idx]
    confidence = float(proba[best_idx])
    decision = LABEL_TO_DECISION.get(label, "suspicious")
    terms = _top_terms(pipeline, text, label)

    return MLPrediction(
        label=label,
        decision=decision,
        confidence=round(confidence, 2),
        top_terms=terms,
    )


def predict_listing(title: str, description: str = "", model_path: Path = DEFAULT_MODEL_PATH) -> MLPrediction:
    return predict_text(combine_text(title, description), model_path=model_path)
