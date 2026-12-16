import tempfile
import unittest
from pathlib import Path

import pandas as pd

from complaint_driver.classifier import ComplaintClassifier
from complaint_driver.io_pipeline import (
    add_review_key,
    classify_frame,
    coverage_summary,
    select_vader_candidates,
    stable_deduplicate,
)
from complaint_driver.lexicon import load_lexicon


LEXICON_PATH = Path(__file__).parents[1] / "complaint_driver_lexicon_v1.json"


class InputPipelineTests(unittest.TestCase):
    def test_deduplicates_before_selecting_vader_candidates(self):
        frame = pd.DataFrame({
            "author_id": ["same", "same"],
            "product_id": ["mini", "full"],
            "submission_time": ["2023-01-01", "2023-01-01"],
            "review_text": ["identical body", "identical body"],
            "review_title": ["Love it", "Hate it"],
            "rating": [5, 5],
            "vader_compound": [0.6, -0.6],
        })
        result = select_vader_candidates(frame)
        self.assertEqual(len(result), 0)

    def test_author_id_is_string_before_deduplication(self):
        frame = pd.DataFrame({
            "author_id": [123, "123"],
            "product_id": ["P1", "P2"],
            "submission_time": ["2023-01-01", "2023-01-01"],
            "review_text": ["same", "same"],
            "rating": [5, 5],
        })
        result = stable_deduplicate(frame)
        self.assertEqual(len(result), 1)

    def test_review_key_is_deterministic(self):
        fixture = pd.DataFrame({
            "author_id": ["123"],
            "product_id": ["P1"],
            "submission_time": ["2023-01-01"],
            "review_text": ["same"],
            "rating": [5],
        })
        first = add_review_key(fixture.copy())["review_key"].tolist()
        second = add_review_key(fixture.copy())["review_key"].tolist()
        self.assertEqual(first, second)

    def test_evidence_reconciles_to_positive_flags(self):
        fixture = pd.DataFrame({
            "review_key": ["a", "b"],
            "analysis_text": [
                "The pump keeps getting stuck.",
                "It does not irritate me.",
            ],
        })
        classifier = ComplaintClassifier(load_lexicon(LEXICON_PATH))
        candidates, evidence = classify_frame(fixture, classifier)
        for dimension in ("reactivity", "sensory", "functional", "packaging", "value"):
            flagged = set(
                candidates.loc[
                    candidates[f"{dimension}_flag"].eq(1), "review_key"
                ]
            )
            evidenced = set(
                evidence.loc[
                    evidence["dimension"].eq(dimension)
                    & evidence["evidence_type"].eq("positive"),
                    "review_key",
                ]
            )
            self.assertEqual(flagged, evidenced)

    def test_coverage_reconciles_to_candidate_sums(self):
        candidates = pd.DataFrame({
            "review_key": ["a", "b"],
            "complaint_target_flag": [1, 0],
            "reactivity_flag": [1, 0],
            "sensory_flag": [0, 0],
            "functional_flag": [0, 0],
            "packaging_flag": [0, 0],
            "value_flag": [0, 0],
            "skin_type": ["dry", "dry"],
            "brand_name": ["A", "A"],
            "price_usd": [10.0, 20.0],
        })
        summary = coverage_summary(candidates, "test")
        overall_reactivity = summary[
            summary["summary_type"].eq("overall")
            & summary["dimension"].eq("reactivity")
        ].iloc[0]
        self.assertEqual(overall_reactivity["candidate_reviews"], 2)
        self.assertEqual(overall_reactivity["flagged_reviews"], 1)


if __name__ == "__main__":
    unittest.main()
