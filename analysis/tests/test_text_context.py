import unittest

from complaint_driver.text_context import sentence_windows


class SentenceWindowTests(unittest.TestCase):
    def test_preserves_adjacent_context(self):
        windows = sentence_windows(
            "It works well. But it pills under makeup! I still use it."
        )
        self.assertEqual(windows[1].sentence, "But it pills under makeup!")
        self.assertEqual(windows[1].previous, "It works well.")
        self.assertEqual(windows[1].following, "I still use it.")

    def test_does_not_split_decimal_price(self):
        windows = sentence_windows("It costs $12.99. Too expensive for the size.")
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0].sentence, "It costs $12.99.")

    def test_handles_html_breaks_and_empty_text(self):
        windows = sentence_windows("Works well.<br><br>Too greasy for daytime.")
        self.assertEqual([window.sentence for window in windows], [
            "Works well.",
            "Too greasy for daytime.",
        ])
        self.assertEqual(sentence_windows(""), [])


if __name__ == "__main__":
    unittest.main()
