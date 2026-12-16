import unittest

import pandas as pd
from rq2_dimension_analysis import INPUT_PATH

from rq2_dimension_analysis import (
    DIMENSIONS,
    dimension_distribution,
    load_data,
    multilabel_outputs,
    recommendation_analysis,
    segment_rates,
)


@unittest.skipUnless(INPUT_PATH.exists(), "needs intermediate data built from the Kaggle dataset")
class RQ2AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()

    def test_frozen_population_and_evidence_cohort(self):
        self.assertEqual(len(self.data), 22_097)
        self.assertEqual(int(self.data["complaint_target_flag"].sum()), 1_969)
        self.assertFalse(self.data["review_key"].duplicated().any())
        self.assertFalse(self.data["content_key"].duplicated().any())

    def test_dimension_distribution_reconciles(self):
        distribution = dimension_distribution(self.data).set_index("dimension")
        expected = {"Sensory": 562, "Functional": 540, "Reactivity": 471, "Packaging": 287, "Value": 232}
        self.assertEqual(distribution["flagged_reviews"].astype(int).to_dict(), expected)
        self.assertEqual(int(distribution["flagged_reviews"].sum()), 2_092)

    def test_multilabel_distribution_reconciles_driver_occurrences(self):
        distribution, matrix, _ = multilabel_outputs(self.data)
        self.assertEqual(int(distribution["reviews"].sum()), 1_969)
        occurrences = int((distribution["driver_count"] * distribution["reviews"]).sum())
        self.assertEqual(occurrences, 2_092)
        self.assertEqual(int(matrix.loc["Sensory", "Functional"]), 38)
        self.assertTrue((matrix.values == matrix.values.T).all())

    def test_skin_type_segment_denominators_reconcile(self):
        rates = segment_rates(self.data, "skin_type_analysis")
        target = rates.loc[rates["dimension"].eq("Any complaint driver")]
        self.assertEqual(int(target["candidate_reviews"].sum()), 22_097)
        self.assertEqual(int(target["flagged_reviews"].sum()), 1_969)

    def test_recommendation_missing_is_excluded(self):
        rates = recommendation_analysis(self.data)
        target = rates.loc[rates["dimension"].eq("Any complaint driver")]
        self.assertEqual(int(target["candidate_reviews"].sum()), 17_557)
        self.assertEqual(int(target["missing_recommendation_reviews"].iloc[0]), 4_540)
        comparison = target.drop_duplicates("dimension").iloc[0]
        self.assertAlmostEqual(comparison["not_recommended_rate"], 142 / 561)
        self.assertAlmostEqual(comparison["recommended_rate"], 1_388 / 16_996)

    def test_every_positive_dimension_has_target(self):
        flags = [f"{dimension}_flag" for dimension in DIMENSIONS]
        invalid = self.data[flags].max(axis=1).ne(self.data["complaint_target_flag"])
        self.assertEqual(int(invalid.sum()), 0)


if __name__ == "__main__":
    unittest.main()
