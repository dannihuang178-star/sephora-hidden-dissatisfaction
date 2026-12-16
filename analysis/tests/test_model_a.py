import unittest

import numpy as np
import pandas as pd
from model_a_nonrecommendation import INPUT_PATH

from model_a_nonrecommendation import ModelAFeatureBuilder, grouped_shap_importance, load_model_data, optimal_f1_threshold


class ModelAFeatureTests(unittest.TestCase):
    def test_rare_categories_are_fitted_from_training_rows_only(self):
        training = pd.DataFrame({
            "brand_name": ["Frequent"] * 3 + ["Rare"],
            "product_id": ["P1"] * 2 + ["P2", "P3"],
            "skin_type": ["dry", None, "oily", "normal"],
            "price_usd": [10, 20, 30, 40],
            "review_text": ["one two", "three", "four five six", "seven"],
            "review_title": ["", "title", "", ""],
        })
        transformer = ModelAFeatureBuilder(brand_min_count=3, product_min_count=2).fit(training)
        test = training.iloc[[0]].copy()
        test["brand_name"] = "TestOnly"
        test["product_id"] = "PX"
        transformed = transformer.transform(test)
        self.assertEqual(transformed.iloc[0]["brand_grouped"], "Other_brand")
        self.assertEqual(transformed.iloc[0]["product_grouped"], "Other_product")
        self.assertEqual(transformed.iloc[0]["review_length_words"], 2)

    @unittest.skipUnless(INPUT_PATH.exists(), "needs intermediate data built from the Kaggle dataset")
    def test_model_sample_excludes_only_missing_outcome(self):
        features, outcome, all_data = load_model_data()
        self.assertEqual(len(all_data), 22_097)
        self.assertEqual(len(features), 17_557)
        self.assertEqual(len(outcome), 17_557)
        self.assertEqual(int(outcome.sum()), 561)
        self.assertEqual(int(all_data["is_recommended"].isna().sum()), 4_540)

    def test_optimal_threshold_is_bounded(self):
        threshold = optimal_f1_threshold(
            pd.Series([0, 0, 1, 1]), np.array([0.1, 0.2, 0.7, 0.8])
        )
        self.assertGreaterEqual(threshold, 0)
        self.assertLessEqual(threshold, 1)

    def test_grouped_shap_aggregates_within_row_before_absolute_value(self):
        shap_values = np.array([[1.0, -1.0, 2.0], [2.0, -1.0, -2.0]])
        feature_names = np.array([
            "categorical__brand_grouped_A",
            "categorical__brand_grouped_B",
            "numeric__rating",
        ])
        grouped, _ = grouped_shap_importance(shap_values, feature_names)
        brand = grouped.set_index("feature_group").loc["Brand"]
        self.assertAlmostEqual(brand["mean_abs_shap"], 0.5)


if __name__ == "__main__":
    unittest.main()
