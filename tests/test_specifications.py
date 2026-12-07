import hashlib
import json
import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "datasets")
)

from build_specifications import DescriptionParser


def parse(html):
    p = DescriptionParser()
    p.feed(html)
    p.close()
    text, flags = p.result()
    return text, flags, p.media


class SpecificationTests(unittest.TestCase):

    def test_math(self):
        text, flags, _ = parse(
            "10<sup>8</sup>, a<sub>i</sub>, 2<sup>15</sup>"
        )
        self.assertEqual(text, "10^{8}, a_{i}, 2^{15}")
        self.assertEqual(set(flags), {"math_sup", "math_sub"})

    def test_preformatted(self):
        text, _, _ = parse("<pre>1  2\n  3\n</pre>")
        self.assertEqual(text, "1  2\n  3")

    def test_media(self):
        text, flags, media = parse(
            '<img src="diagram.png" alt="Example">'
            '<object data="figure.png"></object>'
        )
        self.assertIn("[MEDIA:img:1]", text)
        self.assertIn("[MEDIA:object:2]", text)
        self.assertEqual(media[0]["reference"], "diagram.png")
        self.assertEqual(media[1]["reference"], "figure.png")

    def test_malformed_math(self):
        _, flags, _ = parse("10<sup>8")
        self.assertIn("math_unbalanced_review", flags)

    def test_hidden_script(self):
        text, _, _ = parse(
            "<script>hidden</script><p>Visible</p>"
        )
        self.assertEqual(text, "Visible")


def check_bundle(path):

    expected = {
        "p00506": ["10^{8}"],
        "p00348": ["10^{9}"],
        "p00893": ["2^{15}"],
        "p01574": ["10^{9}", "10^{5}"],
        "p02115": ["10^{5}", "10^{9}"]
    }

    checked = []
    media_total = 0
    math_total = 0

    with zipfile.ZipFile(path) as z:
        rows = [
            json.loads(line)
            for line in z.read("review_sample.jsonl").splitlines()
        ]

        assert len(rows) == 61

        for r in rows:
            pid = r["problem_id"]
            raw = z.read(f"original_html/{pid}.html")

            assert hashlib.sha256(raw).hexdigest() == \
                r["description_sha256"], pid

            assert hashlib.sha256(
                r["text"].encode("utf-8")
            ).hexdigest() == r["text_sha256"], pid

            text, flags, media = parse(raw.decode("utf-8-sig"))

            assert text.strip(), pid

            for token in expected.get(pid, []):
                assert token in text, (pid, token)

            for i, m in enumerate(media, 1):
                assert f'[MEDIA:{m["tag"]}:{i}]' in text, pid

            media_total += len(media)
            math_total += any(
                f.startswith("math_") for f in flags
            )
            checked.append(pid)

    assert len(set(checked)) == 61
    assert set(expected).issubset(checked)
    assert media_total == 29
    assert math_total == 13

    print(json.dumps({
        "regression_pass": True,
        "problems_checked": len(checked),
        "media_elements": media_total,
        "math_flagged_problems": math_total,
        "known_math_regressions_corrected": len(expected),
        "semantic_certification": False
    }, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        check_bundle(sys.argv[1])
    else:
        unittest.main()
