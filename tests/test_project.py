import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PATH
from src.data import load_dataset
from src.modeling import train_model, load_model, predict_salary

class SalaryPredictorTests(unittest.TestCase):
    def test_dataset_loads_and_has_expected_columns(self):
        df = load_dataset()
        self.assertEqual(list(df.columns), ["YearsExperience", "Salary"])
        self.assertEqual(len(df), 30)
        self.assertFalse(df.isna().any().any())

    def test_training_and_saved_model_prediction(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.pkl"
            metrics_path = Path(tmp) / "metrics.json"
            model, metrics = train_model(model_path=model_path, metrics_path=metrics_path)
            self.assertTrue(model_path.exists())
            self.assertTrue(metrics_path.exists())
            reloaded = load_model(model_path)
            prediction = predict_salary(reloaded, 5.0)
            self.assertTrue(np.isfinite(prediction))
            self.assertGreater(prediction, 0)
            self.assertEqual(metrics["rows"], 30)
            self.assertEqual(metrics["train_rows"] + metrics["test_rows"], 30)

    def test_invalid_prediction_inputs(self):
        model, _ = train_model()
        for value in (-1, 51, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                predict_salary(model, value)

    def test_prediction_rejects_non_numeric_and_boolean_inputs(self):
        model, _ = train_model()
        for value in (None, "not-a-number", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                predict_salary(model, value)

    def test_dataset_rejects_infinite_numeric_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.csv"
            pd.DataFrame({"YearsExperience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                          "Salary": [10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, float("inf")]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_dataset(path)

    def test_prediction_in_training_range(self):
        model, _ = train_model()
        result = predict_salary(model, 5.0)
        self.assertGreater(result, 0)
        self.assertLess(result, 150000)

if __name__ == "__main__":
    unittest.main()
