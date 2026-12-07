import tempfile
import unittest
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "datasets")
)

from build_candidate_pool import select


class PoolTests(unittest.TestCase):

    def test_order_and_dedup(self):

        with tempfile.TemporaryDirectory() as tmp:

            root = Path(tmp)
            path = root / "p1" / "Python"
            path.mkdir(parents=True)

            rows = []

            for i, code in enumerate(["a", "a", "b", "c", ""]):
                sid = str(i)

                (path / (sid + ".py")).write_text(code)

                rows.append(dict(
                    submission_id=sid,
                    language="Python",
                    filename_ext="py"
                ))

            args = (
                root, "p1", "python",
                "Accepted", 42, 5
            )

            a, ar = select(rows, *args, set())
            b, br = select(list(reversed(rows)), *args, set())

            self.assertEqual((a, ar), (b, br))
            self.assertEqual(len(a), 3)

            self.assertEqual(ar, {
                "repeated_selected_code": 1,
                "empty_source": 1
            })

            c, cr = select(
                rows, *args,
                {r["code_sha256"] for r in a}
            )

            self.assertEqual(c, [])
            self.assertEqual(cr["repeated_selected_code"], 4)


if __name__ == "__main__":
    unittest.main()
