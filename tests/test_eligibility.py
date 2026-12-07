import sys
import unittest
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "datasets")
)

from audit_eligibility import specification_status, token_lengths


class MockTokenizer:

    def __call__(self, texts, **kwargs):

        assert kwargs["truncation"] is False
        assert kwargs["add_special_tokens"] is True

        return {
            "input_ids": [
                list(range(len(t.split()) + 2))
                for t in texts
            ]
        }


class EligibilityTests(unittest.TestCase):

    def test_missing(self):
        self.assertEqual(
            specification_status({
                "status": "missing",
                "flags": []
            }),
            "missing_or_unusable"
        )

    def test_valid_math(self):
        self.assertEqual(
            specification_status({
                "status": "candidate_text",
                "flags": ["math_sup", "math_sub"]
            }),
            "text_candidate"
        )

    def test_unbalanced_math(self):
        self.assertEqual(
            specification_status({
                "status": "candidate_text",
                "flags": ["math_unbalanced_review"]
            }),
            "markup_review"
        )

    def test_media(self):
        self.assertEqual(
            specification_status({
                "status": "candidate_text",
                "flags": ["nontext_img"]
            }),
            "media_review"
        )

    def test_token_length(self):
        self.assertEqual(
            token_lengths(
                MockTokenizer(), ["a b c", "a"]
            ),
            [5, 3]
        )


if __name__ == "__main__":
    unittest.main()
