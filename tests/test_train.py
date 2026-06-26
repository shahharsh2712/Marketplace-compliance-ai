"""Smoke tests for ML training and prediction."""

import tempfile
import unittest
from pathlib import Path

from src.predict import predict_listing
from src.train import train

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE = REPO_ROOT / "data" / "samples" / "listings_sample.csv"


class TestTrainPipeline(unittest.TestCase):
    def test_train_and_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.joblib"
            metrics = Path(tmp) / "metrics.json"
            result = train(
                model_path=model,
                metrics_path=metrics,
                data_paths=[SAMPLE],
            )
            self.assertGreaterEqual(result["n_samples"], 5)
            self.assertTrue(model.is_file())

            pred = predict_listing("Replica fake nike shoes", model_path=model)
            self.assertIn(pred.label, {"counterfeit", "safe", "counterfeit_like"})
            self.assertGreater(pred.confidence, 0)


if __name__ == "__main__":
    unittest.main()
