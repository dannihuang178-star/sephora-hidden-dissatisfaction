import unittest
from pathlib import Path

from complaint_driver.classifier import ComplaintClassifier
from complaint_driver.lexicon import load_lexicon


LEXICON_PATH = Path(__file__).parents[1] / "complaint_driver_lexicon_v1_1.json"


class ClassifierV11BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = ComplaintClassifier(load_lexicon(LEXICON_PATH))

    def test_zero_irritation_is_negated(self):
        result = self.classifier.classify("It causes zero irritation and works beautifully.")
        self.assertEqual(result.flags["reactivity"], 0)

    def test_without_any_redness_is_negated(self):
        result = self.classifier.classify("I can use it daily without any redness or burning.")
        self.assertEqual(result.flags["reactivity"], 0)

    def test_previous_routine_complaint_is_excluded(self):
        result = self.classifier.classify(
            "My previous routine caused terrible dryness. This serum restored my skin."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_other_product_failure_is_excluded(self):
        result = self.classifier.classify(
            "Other products did not work, but this cleanser cleared my skin."
        )
        self.assertEqual(result.flags["functional"], 0)

    def test_tolerated_smell_is_excluded(self):
        result = self.classifier.classify(
            "It smells awful at first, but it fades quickly and does not discourage me from using it."
        )
        self.assertEqual(result.flags["sensory"], 0)

    def test_overdispensing_and_waste_are_packaging(self):
        result = self.classifier.classify(
            "The dispenser releases too much product and wastes half of it."
        )
        self.assertEqual(result.flags["packaging"], 1)

    def test_hygiene_problem_is_packaging(self):
        result = self.classifier.classify(
            "The open jar is unhygienic because I have to dip my fingers into it."
        )
        self.assertEqual(result.flags["packaging"], 1)

    def test_product_access_workaround_is_packaging(self):
        result = self.classifier.classify(
            "I have to dismantle the pump and dig out the last bit with a spatula."
        )
        self.assertEqual(result.flags["packaging"], 1)

    def test_partial_effect_with_remaining_problem_is_functional(self):
        result = self.classifier.classify(
            "There is minimal improvement, but my skin is still oily after several weeks."
        )
        self.assertEqual(result.flags["functional"], 1)

    def test_category_specific_removal_failure_is_functional(self):
        result = self.classifier.classify(
            "It does a poor job of removing eye makeup."
        )
        self.assertEqual(result.flags["functional"], 1)

    def test_insufficient_moisture_is_functional(self):
        result = self.classifier.classify(
            "It is somewhat moisturizing but not quite enough for winter."
        )
        self.assertEqual(result.flags["functional"], 1)

    def test_recurring_price_barrier_is_value(self):
        result = self.classifier.classify(
            "The steep price means I have to wait for a sale before repurchasing."
        )
        self.assertEqual(result.flags["value"], 1)

    def test_does_not_smell_bad_is_excluded(self):
        result = self.classifier.classify("It has a faint scent and does not smell bad.")
        self.assertEqual(result.flags["sensory"], 0)

    def test_did_not_mind_other_reviewers_smell_is_excluded(self):
        result = self.classifier.classify(
            "I did not mind the smell at all, although other reviewers said it smelled bad."
        )
        self.assertEqual(result.flags["sensory"], 0)

    def test_packaging_problem_explicitly_minimized_is_excluded(self):
        result = self.classifier.classify(
            "The pump sometimes releases too much product, but this is not usually a problem."
        )
        self.assertEqual(result.flags["packaging"], 0)

    def test_waste_prevention_is_not_packaging_complaint(self):
        result = self.classifier.classify(
            "The dispenser keeps product waste to a minimum and creates no mess."
        )
        self.assertEqual(result.flags["packaging"], 0)

    def test_no_white_cast_is_excluded(self):
        result = self.classifier.classify("It does not leave a white cast.")
        self.assertEqual(result.flags["functional"], 0)
        self.assertEqual(result.flags["sensory"], 0)

    def test_not_oily_but_hydrating_is_not_insufficiency(self):
        result = self.classifier.classify("It is not oily, but it is still hydrating.")
        self.assertEqual(result.flags["functional"], 0)

    def test_positive_partial_improvement_is_not_failure(self):
        result = self.classifier.classify(
            "I still get slightly oily, but my makeup no longer slides off like it used to."
        )
        self.assertEqual(result.flags["functional"], 0)

    def test_hypothetical_failure_is_excluded(self):
        result = self.classifier.classify(
            "Even if it does not work for you, it is affordable enough to try."
        )
        self.assertEqual(result.flags["functional"], 0)

    def test_named_other_lip_products_are_excluded(self):
        result = self.classifier.classify(
            "I tried Vaseline and Chapstick, but they were too sticky and did not work. This balm soothed my lips."
        )
        self.assertEqual(result.flags["sensory"], 0)
        self.assertEqual(result.flags["functional"], 0)

    def test_instructional_misuse_warning_is_excluded(self):
        result = self.classifier.classify(
            "Never let the mask dry on your skin. It is too drying if you ignore the directions."
        )
        self.assertEqual(result.flags["sensory"], 0)

    def test_packaging_issue_not_usually_a_problem_is_excluded(self):
        result = self.classifier.classify(
            "The pump sometimes shoots out too much product. This is not usually a problem though."
        )
        self.assertEqual(result.flags["packaging"], 0)

    def test_reaction_before_using_current_product_is_excluded(self):
        result = self.classifier.classify(
            "Before using this serum, a chemical peel broke me out badly. This serum cleared it."
        )
        self.assertEqual(result.flags["reactivity"], 0)

    def test_pump_failure_is_not_functional_dimension(self):
        result = self.classifier.classify("The pump does not always work and releases too much.")
        self.assertEqual(result.flags["functional"], 0)
        self.assertEqual(result.flags["packaging"], 1)

    def test_named_comparison_moisturizer_failure_is_excluded(self):
        result = self.classifier.classify(
            "I tried switching to the Biossance moisturizer, but it was not hydrating enough. This cream still works for me."
        )
        self.assertEqual(result.flags["functional"], 0)

    def test_other_reviewers_packaging_claim_is_refuted(self):
        result = self.classifier.classify(
            "I do not know what other reviewers mean when they say you cannot get all the product out; mine was empty."
        )
        self.assertEqual(result.flags["packaging"], 0)


if __name__ == "__main__":
    unittest.main()
