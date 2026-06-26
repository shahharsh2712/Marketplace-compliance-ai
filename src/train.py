"""Train TF-IDF + logistic regression listing classifier."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline

from src.preprocess import load_labeled_dataset
from src.rules import LABEL_TO_DECISION

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "listing_classifier.joblib"
DEFAULT_METRICS_PATH = REPO_ROOT / "models" / "training_metrics.json"


def label_to_decision(label: str) -> str:
    return LABEL_TO_DECISION.get(label, "suspicious")


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=5000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _evaluate_cv(texts: list[str], labels: list[str]) -> dict:
    """Leave-one-out CV when the dataset is too small to split."""
    pipeline = build_pipeline()
    loo = LeaveOneOut()
    y_true = np.array(labels)
    y_pred = cross_val_predict(pipeline, texts, labels, cv=loo)

    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    return {
        "mode": "leave_one_out_cv",
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": {
            "labels": sorted(set(labels)),
            "matrix": confusion_matrix(y_true, y_pred, labels=sorted(set(labels))).tolist(),
        },
    }


def _evaluate_fit(pipeline: Pipeline, texts: list[str], labels: list[str]) -> dict:
    y_pred = pipeline.predict(texts)
    y_true = np.array(labels)
    report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)
    return {
        "mode": "train_set",
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "classification_report": report,
        "warning": "Metrics on training data only — add more labeled rows for reliable scores.",
    }


def _prohibited_metrics(labels: list[str], predictions: list[str]) -> dict:
    """Binary view: prohibited vs not (business-oriented)."""
    prohibited_labels = {
        k for k, v in LABEL_TO_DECISION.items() if v == "prohibited"
    }

    y_true = [1 if y in prohibited_labels else 0 for y in labels]
    y_pred = [1 if y in prohibited_labels else 0 for y in predictions]

    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positives": int(sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)),
        "false_negatives": int(sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)),
    }


def train(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    data_paths: list[Path] | None = None,
) -> dict:
    rows = load_labeled_dataset(data_paths)
    if len(rows) < 5:
        raise ValueError(
            f"Need at least 5 labeled rows to train; found {len(rows)}. "
            "Add data to data/samples/listings_sample.csv or data/processed/listings_labeled.csv"
        )

    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    label_counts = Counter(labels)

    pipeline = build_pipeline()
    pipeline.fit(texts, labels)

    if len(rows) < 100:
        metrics = _evaluate_cv(texts, labels)
        cv_preds = cross_val_predict(build_pipeline(), texts, labels, cv=LeaveOneOut())
        metrics["prohibited_binary"] = _prohibited_metrics(labels, list(cv_preds))
    else:
        metrics = _evaluate_fit(pipeline, texts, labels)
        metrics["prohibited_binary"] = _prohibited_metrics(
            labels, list(pipeline.predict(texts))
        )

    metrics["n_samples"] = len(rows)
    metrics["label_counts"] = dict(label_counts)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "labels": sorted(set(labels)),
        },
        model_path,
    )

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
