import unittest
from pathlib import Path

from complaint_driver.classifier import ComplaintClassifier, DIMENSIONS
from complaint_driver.lexicon import load_lexicon


LEXICON_PATH = Path(__file__).parents[1] / "complaint_driver_lexicon_v1.json"


class ClassifierBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = ComplaintClassifier(load_lexicon(LEXICON_PATH))

    def test_negated_reactivity_is_excluded(self):
        result = self.classifier.classify(
            "It doesn't irritate me and causes no breakouts."
        )
        self.assertEqual(result.complaint_target_flag, 0)
        self.assertEqual(result.flags["reactivity"], 0)

    def test_resolved_historical_acne_is_excluded(self):
        result = self.classifier.classify(
            "My acne was terrible, but this cleared it completely."
        )
        self.assertEqual(result.complaint_target_flag, 0)

    def test_explicit_price_barrier_survives_recommendation(self):
        result = self.classifier.classify(
            "It works perfectly, but it is too expensive to repurchase."
        )
        self.assertEqual(result.flags["value"], 1)

    def test_expensive_but_worth_it_is_excluded(self):
        result = self.classifier.classify(
            "It is expensive but completely worth it."
        )
        self.assertEqual(result.flags["value"], 0)

    def test_pump_and_expensive_do_not_auto_trigger_value(self):
        result = self.classifier.classify(
            "The pump wastes this expensive serum."
        )
        self.assertEqual(result.flags["packaging"], 1)
        self.assertEqual(result.flags["value"], 0)

    def test_independent_price_sentence_adds_value(self):
        result = self.classifier.classify(
            "The pump wastes product. It is too expensive to repurchase."
        )
        self.assertEqual(result.flags["packaging"], 1)
        self.assertEqual(result.flags["value"], 1)

    def test_material_sensory_workaround_is_retained(self):
        result = self.classifier.classify(
            "It stays greasy unless I cover it with makeup."
        )
        self.assertEqual(result.flags["sensory"], 1)

    def test_dismissed_sensory_caveat_is_excluded(self):
        result = self.classifier.classify(
            "The scent is unusual but it does not bother me."
        )
        self.assertEqual(result.flags["sensory"], 0)

    def test_positive_flags_have_dimension_specific_evidence(self):
        result = self.classifier.classify(
            "It is too sticky and it made me break out."
        )
        self.assertEqual(result.flags["sensory"], 1)
        self.assertEqual(result.flags["reactivity"], 1)
        evidenced = {item.dimension for item in result.evidence}
        self.assertEqual(evidenced, {"sensory", "reactivity"})

    def test_record_invariants(self):
        result = self.classifier.classify("The pump keeps getting stuck.")
        record = result.as_record()
        self.assertEqual(record["complaint_target_flag"], 1)
        self.assertEqual(record["multi_label_count"], 1)
        self.assertEqual(record["no_driver_matched"], 0)
        self.assertTrue(all(record[f"{name}_flag"] in (0, 1) for name in DIMENSIONS))

    def test_other_reviewers_complaint_is_not_current_product_complaint(self):
        result = self.classifier.classify(
            "People reviewing the taste say it is not good. It is truly not bad."
        )
        self.assertEqual(result.complaint_target_flag, 0)

    def test_neutral_nothing_special_is_not_functional_complaint(self):
        result = self.classifier.classify(
            "Fine product. It is a thin cream moisturizer. To me it was nothing special."
        )
        self.assertEqual(result.flags["functional"], 0)

    def test_short_lived_tingle_is_not_functional_failure(self):
        result = self.classifier.classify(
            "The minty tingle does not last long, which is fine. The balm works well."
        )
        self.assertEqual(result.flags["functional"], 0)

    def test_without_causing_irritation_is_excluded(self):
        result = self.classifier.classify(
            "It moisturizes without clogging pores or causing irritation."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_prior_product_breakout_is_not_attributed_to_current_product(self):
        result = self.classifier.classify(
            "The other cream made me break out. This moisturizer calmed my skin."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_bad_smell_is_sensory_complaint_even_when_product_works(self):
        result = self.classifier.classify(
            "This smells pretty bad but works very well."
        )
        self.assertEqual(result.flags["sensory"], 1)

    def test_expensive_despite_results_is_value_complaint(self):
        result = self.classifier.classify(
            "It delivers great results. I cannot say it is worth every penny because it is incredibly expensive."
        )
        self.assertEqual(result.flags["value"], 1)

    def test_resolved_adjustment_breakout_is_not_current_dissatisfaction(self):
        result = self.classifier.classify(
            "The first week I started breaking out, but it was an adjustment period. After it was over my skin became clear."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_prior_treatments_referred_to_as_they_are_excluded(self):
        result = self.classifier.classify(
            "I tried many treatments. They made my acne worse. This is the only one that works for me."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_few_other_things_irritated_but_this_did_not_is_excluded(self):
        result = self.classifier.classify(
            "I used a few things that irritated my skin. This did not. It visibly helped."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_prior_ingredient_reaction_helped_by_current_product_is_excluded(self):
        result = self.classifier.classify(
            "I got an allergic reaction after trying witch hazel. This mask helped and cleared it up."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_smaller_acne_followed_by_clear_skin_is_improvement(self):
        result = self.classifier.classify(
            "After using it for two weeks, I started getting smaller acne. Three months later my skin was clear."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_few_things_irritated_followed_by_this_did_not_is_excluded_in_same_window(self):
        result = self.classifier.classify(
            "I used a few things that made it worse or irritated my skin. This didn't. I apply this moisturizer after washing."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_reaction_process_before_mask_purchase_is_historical(self):
        result = self.classifier.classify(
            "After the reaction I started breaking out. My face hurt through the entire process. I got this mask after and it relieved the pain."
        )
        self.assertEqual(result.flags["reactivity"], 0)


if __name__ == "__main__":
    unittest.main()
