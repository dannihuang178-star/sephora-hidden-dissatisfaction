import unittest

import pandas as pd

from complaint_driver.evaluation import binary_metrics, evaluate_frame


class EvaluationTests(unittest.TestCase):
    def test_binary_metrics(self):
        metrics = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["tn"], 1)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)

    def test_support_below_ten_is_exploratory(self):
        metrics = binary_metrics([1] * 6 + [0] * 4, [1] * 6 + [0] * 4)
        self.assertEqual(metrics["positive_support"], 6)
        self.assertTrue(metrics["exploratory"])

    def test_support_ten_is_not_automatically_exploratory(self):
        metrics = binary_metrics([1] * 10, [1] * 10)
        self.assertFalse(metrics["exploratory"])

    def test_evaluate_frame_labels_development_metrics(self):
        actual = pd.DataFrame({
            "manual_label": [1, 0],
            "reactivity_flag": [1, 0],
            "sensory_flag": [0, 0],
            "functional_flag": [0, 0],
            "packaging_flag": [0, 0],
            "value_flag": [0, 0],
        })
        predicted = pd.DataFrame({
            "complaint_target_flag": [1, 0],
            "reactivity_flag": [1, 0],
            "sensory_flag": [0, 0],
            "functional_flag": [0, 0],
            "packaging_flag": [0, 0],
            "value_flag": [0, 0],
        })
        result = evaluate_frame(actual, predicted, dataset_role="development")
        self.assertEqual(result["dataset_role"], "development")
        self.assertFalse(result["independent_validation"])
        self.assertEqual(result["exact_match_rate"], 1.0)
        self.assertEqual(result["hamming_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
