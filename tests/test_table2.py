import json
import tempfile
import unittest
from pathlib import Path
import importlib.util


@unittest.skipUnless(importlib.util.find_spec("numpy"), "install NumPy to test Table 2")
class TableTwo(unittest.TestCase):
    def test_metric(self):
        import numpy as np
        from reproduction.table2 import macro_f1
        scores = macro_f1(np.array([[4, 0, 0, 3], [0, 1, 2, 0], [2, 1, 0, 1]]))
        np.testing.assert_allclose(scores, [1, 0, 2 / 5 + 1 / 3])

    def test_alignment(self):
        from reproduction.table2 import DATA, load_counts
        counts = load_counts(DATA / "table2_counts.json.bz2")
        self.assertEqual(len(counts), 156)
        self.assertTrue(all(a.shape == (311, 4) for a in counts.values()))
        raw = {key: a.tolist() for key, a in counts.items()}
        row = raw["M1/123/k3/nearest"][0]
        row[:] = row[2:] + row[:2] if sum(row[:2]) != sum(row[2:]) else [sum(row), 0, 0, 0]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "changed.json"
            path.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "Target totals"):
                load_counts(path)
