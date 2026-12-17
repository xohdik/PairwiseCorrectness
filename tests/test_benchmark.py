import tempfile
import unittest
from pathlib import Path
from benchmark import ROOT, audit


class TestAudit(unittest.TestCase):
    def read(self, lines):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "pairs.csv"
            file.write_text("split,problem_id,left_hash,right_hash,label\n" + lines)
            return audit(file)["train_to_test"]

    def test_example(self):
        data = audit(ROOT / "examples/pairs.csv")
        self.assertEqual(data["train_to_test"]["accepted_seen"], 1)
        self.assertEqual(data["train_validation_to_test"]["either_seen"], 2)
        self.assertEqual(data["train_validation_to_test"]["pair_seen"], 0)

    def test_reverse(self):
        counts = self.read("train,p,a,b,0\ntest,p,b,a,1")
        for key in counts:
            self.assertEqual(counts[key], 1, key)

    def test_distinct_pairs(self):
        counts = self.read("train,p,a,b,0\ntrain,q,c,d,0\ntest,z,a,d,0")
        self.assertEqual((counts["both_seen"], counts["pair_seen"], counts["problem_seen"]), (1, 0, 0))

    def test_invalid(self):
        for target in ("test,p,a,a,1", "test,p,a,,1", "eval,p,b,c,0", "test,p,a,b,2", ""):
            with self.assertRaises(ValueError):
                self.read("train,p,a,b,0\n" + target)
