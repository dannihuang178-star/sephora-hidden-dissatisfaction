import unittest
from pathlib import Path

import pandas as pd

from run_complaint_driver_pipeline import (
    ARCHIVE,
    HERE,
    development_predictions,
    prepare_holdout_frame,
)


class RunnerTests(unittest.TestCase):
    def test_archive_path_is_inside_project_workspace(self):
        self.assertEqual(ARCHIVE, HERE.parent / "data" / "raw")

    def test_development_predictions_preserve_sample_id(self):
        development = pd.DataFrame({
            "sample_id": [1],
            "rating": [5],
            "review_title": ["Price problem"],
            "review_text": ["It works, but it is too expensive to repurchase."],
            "manual_label": [1],
            "reactivity_flag": [0],
            "sensory_flag": [0],
            "functional_flag": [0],
            "packaging_flag": [0],
            "value_flag": [1],
        })
        actual, predicted, evidence = development_predictions(development)
        self.assertEqual(actual.iloc[0]["sample_id"], 1)
        self.assertEqual(predicted.iloc[0]["value_flag"], 1)
        self.assertFalse(evidence.empty)

    def test_holdout_excludes_development_content_keys(self):
        candidates = pd.DataFrame({
            "content_key": ["dev", "new1", "new2"],
            "review_key": ["a", "b", "c"],
        })
        holdout = prepare_holdout_frame(
            candidates,
            development_content_keys={"dev"},
            sample_size=2,
            seed=42,
        )
        self.assertEqual(set(holdout["content_key"]), {"new1", "new2"})
        self.assertTrue(holdout["manual_label"].isna().all())
        self.assertTrue(holdout["review_status"].eq("unlabelled").all())


if __name__ == "__main__":
    unittest.main()
