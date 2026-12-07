import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "datasets")
)

from build_matched_pairs import make_pairs, REGIMES


def group():

    def candidate(prefix, i):
        sid = prefix + str(i)
        return {
            "submission_id": sid,
            "code_sha256": sid,
            "source_path": sid + ".py"
        }

    return {
        "problem_id": "p00001",
        "language": "python",
        "accepted": [
            candidate("AC", i) for i in range(5)
        ],
        "wrong_answer": [
            candidate("WA", i) for i in range(5)
        ]
    }


class MatchedPairTests(unittest.TestCase):

    def test_reuse(self):

        for k in REGIMES:
            pairs = make_pairs(group(), k, 42)
            counts = Counter(
                p["accepted_id"] for p in pairs
            )
            self.assertEqual(max(counts.values()), k)
            self.assertEqual(len(pairs), 5)

    def test_matched_wrong_answers(self):

        reference = make_pairs(group(), 1, 42)

        for k in REGIMES:
            pairs = make_pairs(group(), k, 42)
            self.assertEqual(
                [(p["wrong_answer_id"], p["label"])
                 for p in pairs],
                [(p["wrong_answer_id"], p["label"])
                 for p in reference]
            )

    def test_label_orientation(self):

        for p in make_pairs(group(), 5, 42):
            correct = (
                p["left_id"] if p["label"] == 0
                else p["right_id"]
            )
            self.assertEqual(correct, p["accepted_id"])

    def test_deterministic(self):

        self.assertEqual(
            make_pairs(group(), 3, 42),
            make_pairs(group(), 3, 42)
        )

    def test_balanced_rotations(self):

        for k in REGIMES:

            counts = Counter()

            for rotation in range(5):
                counts.update(
                    p["accepted_id"]
                    for p in make_pairs(
                        group(), k, 42, rotation
                    )
                )

            self.assertEqual(
                sorted(counts.values()), [5] * 5
            )


if __name__ == "__main__":
    unittest.main()
