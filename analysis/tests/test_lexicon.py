import unittest
from pathlib import Path

from complaint_driver.lexicon import LexiconError, load_lexicon


LEXICON_PATH = Path(__file__).parents[1] / "complaint_driver_lexicon_v1.json"


class LexiconTests(unittest.TestCase):
    def test_loads_all_five_dimensions(self):
        lexicon = load_lexicon(LEXICON_PATH)
        self.assertEqual(
            set(lexicon["dimensions"]),
            {"reactivity", "sensory", "functional", "packaging", "value"},
        )

    def test_rejects_active_pattern_without_provenance(self):
        bad = {
            "lexicon_version": "test",
            "dimensions": {
                dimension: {
                    "strong_patterns": (
                        [{"id": "bad", "pattern": "expensive"}]
                        if dimension == "value"
                        else []
                    ),
                    "conditional_patterns": [],
                    "exclusion_patterns": [],
                }
                for dimension in (
                    "reactivity",
                    "sensory",
                    "functional",
                    "packaging",
                    "value",
                )
            },
        }
        with self.assertRaises(LexiconError):
            load_lexicon(bad)

    def test_rejects_invalid_regex(self):
        bad = {
            "lexicon_version": "test",
            "dimensions": {
                dimension: {
                    "strong_patterns": (
                        [{
                            "id": "bad_regex",
                            "pattern": "(",
                            "source": "test",
                            "rationale": "test malformed pattern",
                        }]
                        if dimension == "value"
                        else []
                    ),
                    "conditional_patterns": [],
                    "exclusion_patterns": [],
                }
                for dimension in (
                    "reactivity",
                    "sensory",
                    "functional",
                    "packaging",
                    "value",
                )
            },
        }
        with self.assertRaises(LexiconError):
            load_lexicon(bad)


if __name__ == "__main__":
    unittest.main()
