"""Train the ML classifier and print metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.train import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, train


def main() -> None:
    parser = argparse.ArgumentParser(description="Train listing classifier (TF-IDF + LogReg).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    args = parser.parse_args()

    metrics = train(model_path=args.model, metrics_path=args.metrics)

    print(f"Saved model -> {args.model}")
    print(f"Saved metrics -> {args.metrics}")
    print(f"\nSamples: {metrics['n_samples']}  |  eval mode: {metrics['mode']}")
    print(
        f"Accuracy: {metrics['accuracy']:.3f}  |  "
        f"Macro F1: {metrics['f1_macro']:.3f}"
    )
    pb = metrics.get("prohibited_binary", {})
    if pb:
        print(
            f"Prohibited (binary) — precision: {pb['precision']:.3f}, "
            f"recall: {pb['recall']:.3f}, "
            f"FP: {pb['false_positives']}, FN: {pb['false_negatives']}"
        )
    if metrics.get("warning"):
        print(f"\nNote: {metrics['warning']}")

    print("\nPer-class report (preview):")
    report = metrics["classification_report"]
    for label, scores in report.items():
        if isinstance(scores, dict) and "f1-score" in scores:
            print(f"  {label:22s}  P={scores['precision']:.2f}  R={scores['recall']:.2f}  F1={scores['f1-score']:.2f}")


if __name__ == "__main__":
    main()
