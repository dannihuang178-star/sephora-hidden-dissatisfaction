import unittest

import model_a_sensitivity as sensitivity


class ModelASensitivityTests(unittest.TestCase):
    def test_main_thresholds_are_frozen(self):
        model = sensitivity.make_logistic(50, 30)
        builder = model.named_steps["preprocess"].named_steps["feature_builder"]
        self.assertEqual(builder.brand_min_count, 50)
        self.assertEqual(builder.product_min_count, 30)

    def test_ablation_removes_only_driver_columns(self):
        model = sensitivity.make_logistic(50, 30, include_drivers=False)
        columns = model.named_steps["preprocess"].named_steps["columns"].transformers[0][2]
        self.assertIn("rating", columns)
        self.assertIn("vader_compound", columns)
        self.assertTrue(set(columns).isdisjoint(set(sensitivity.base.DRIVER_COLUMNS)))

    def test_without_rating_retains_complaint_flags(self):
        model = sensitivity.make_logistic(50, 30, include_rating=False)
        columns = model.named_steps["preprocess"].named_steps["columns"].transformers[0][2]
        self.assertNotIn("rating", columns)
        self.assertTrue(set(sensitivity.base.DRIVER_COLUMNS).issubset(columns))


if __name__ == "__main__":
    unittest.main()
