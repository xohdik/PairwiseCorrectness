"""Verify source-to-text fidelity without claiming semantic certification."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import bs4
from bs4 import BeautifulSoup
from build_specifications import DescriptionParser


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def compact(text):
    return re.sub(r"\s+", "", text)


def inspect(raw, expected):

    html = raw.decode("utf-8-sig")

    # Exact reconstruction with the registered extractor.

    parser = DescriptionParser()
    parser.feed(html)
    parser.close()

    reconstructed, flags = parser.result()

    # Separate HTML tree traversal.

    soup = BeautifulSoup(html, "html.parser")

    scripts = [
        {
            "src": t.get("src"),
            "type": t.get("type")
        }
        for t in soup.find_all("script")
    ]

    counts = {
        "pre": len(soup.find_all("pre")),
        "sub": len(soup.find_all("sub")),
        "sup": len(soup.find_all("sup")),
        "tables": len(soup.find_all("table")),
        "scripts": len(scripts)
    }

    for t in soup.find_all([
        "head", "script", "style",
        "noscript", "template"
    ]):
        if t.parent is not None:
            t.decompose()

    for t in reversed(soup.find_all(["sup", "sub"])):

        prefix = "^{" if t.name == "sup" else "_{"

        t.replace_with(
            prefix + t.get_text() + "}"
        )

    for pre in soup.find_all("pre"):
        for t in pre.find_all("br"):
            t.replace_with("\n")

    visible_match = (
        compact(soup.get_text()) == compact(expected)
    )

    cursor = 0
    preserved = 0
    missing_blocks = []

    for i, pre in enumerate(soup.find_all("pre")):

        block = pre.get_text().strip()

        position = expected.find(block, cursor)

        if position < 0:
            missing_blocks.append(i)
        else:
            preserved += 1
            cursor = position + len(block)

    issues = []

    if reconstructed != expected:
        issues.append("extractor_replay_mismatch")

    if not visible_match:
        issues.append("visible_text_mismatch")

    if missing_blocks:
        issues.append("preformatted_block_mismatch")

    if set(flags) - {"math_sup", "math_sub"}:
        issues.append("unexpected_extraction_flags")

    return {
        "extractor_replay_match": reconstructed == expected,
        "visible_text_match": visible_match,
        "preformatted_blocks_preserved": preserved,
        "missing_preformatted_blocks": missing_blocks,
        "element_counts": counts,
        "script_references": scripts,
        "flags": flags,
        "structural_issues": issues,
        "structural_pass": not issues,
        "semantic_certification": False
    }


def self_test():

    raw = (
        "<h1>Task</h1>"
        "<p>10<sup>8</sup>, a<sub>i</sub></p>"
        "<pre>1  2\n3  4</pre>"
        "<script>ignored</script>"
    ).encode()

    p = DescriptionParser()
    p.feed(raw.decode())
    p.close()
    text, _ = p.result()

    good = inspect(raw, text)

    assert good["structural_pass"]
    assert good["preformatted_blocks_preserved"] == 1
    assert good["semantic_certification"] is False

    bad_math = inspect(
        raw, text.replace("10^{8}", "108")
    )

    assert not bad_math["structural_pass"]
    assert not bad_math["visible_text_match"]

    bad_sample = inspect(
        raw, text.replace("1  2", "1 2")
    )

    assert not bad_sample["structural_pass"]
    assert bad_sample["missing_preformatted_blocks"] == [0]

    print("[PASS] Mathematical corruption detection")
    print("[PASS] Sample formatting corruption detection")
    print("[PASS] Exact extraction replay")


def audit(inventory, review, descriptions, output):

    summary = load(review / "summary.json")

    spec_file = inventory / "specifications.jsonl"
    queue_file = review / "review_queue.csv"
    sample_file = review / "review_sample.jsonl"

    assert sha(spec_file.read_bytes()) == \
        summary["specification_inventory_sha256"]

    for path in (queue_file, sample_file):

        assert sha(path.read_bytes()) == \
            summary["output_hashes"][path.name]

    specs = {}

    for r in rows(spec_file):

        pid = r["problem_id"]
        assert pid not in specs
        specs[pid] = r

    with queue_file.open(encoding="utf-8") as f:
        queue = list(csv.DictReader(f))

    assert len(queue) == 2564

    assert len({
        r["problem_id"] for r in queue
    }) == len(queue)

    assert sum(
        int(r["pair_count_per_regime"])
        for r in queue
    ) == 41705

    sample_ids = {
        r["problem_id"] for r in rows(sample_file)
    }

    assert len(sample_ids) == 61

    assert sample_ids == {
        r["problem_id"] for r in queue
        if r["selected_for_review"] == "True"
    }

    output.mkdir(parents=True, exist_ok=False)

    totals = Counter()
    sampled = Counter()
    issues = Counter()

    with (output / "fidelity_records.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for i, q in enumerate(queue, 1):

            pid = q["problem_id"]
            r = specs[pid]

            assert r["status"] == "candidate_text"

            raw = (
                descriptions / (pid + ".html")
            ).read_bytes()

            assert sha(raw) == \
                r["description_sha256"] == \
                q["description_sha256"], pid

            text = r["text"]

            assert sha(text.encode("utf-8")) == \
                r["text_sha256"] == \
                q["text_sha256"], pid

            result = inspect(raw, text)

            result["problem_id"] = pid
            result["pair_count_per_regime"] = int(
                q["pair_count_per_regime"]
            )

            result["sampled"] = pid in sample_ids

            counters = [totals]

            if pid in sample_ids:
                counters.append(sampled)

            for c in counters:

                c["problems"] += 1

                c["structural_pass"] += result[
                    "structural_pass"
                ]

                c["structural_review"] += not result[
                    "structural_pass"
                ]

                c["preformatted_blocks"] += result[
                    "element_counts"
                ]["pre"]

                c["preserved_preformatted_blocks"] += result[
                    "preformatted_blocks_preserved"
                ]

                c["script_bearing_problems"] += bool(
                    result["script_references"]
                )

                c["pairs_per_regime"] += result[
                    "pair_count_per_regime"
                ]

                if not result["structural_pass"]:
                    c["review_pairs_per_regime"] += result[
                        "pair_count_per_regime"
                    ]

            issues.update(result["structural_issues"])

            f.write(
                json.dumps(
                    result, sort_keys=True
                ) + "\n"
            )

            if i % 250 == 0:
                print(
                    f"Verified {i}/{len(queue)} problems",
                    flush=True
                )

    assert totals["problems"] == 2564

    assert totals["pairs_per_regime"] == 41705

    assert (
        totals["structural_pass"]
        + totals["structural_review"]
    ) == 2564

    # Reproduce the independently inspected sample.

    assert sampled["problems"] == 61
    assert sampled["structural_pass"] == 61
    assert sampled["preformatted_blocks"] == 333
    assert sampled["preserved_preformatted_blocks"] == 333

    report = {
        "version": "1.0.0",
        "beautifulsoup_version": bs4.__version__,
        "extractor_sha256": sha(
            Path(__file__).with_name(
                "build_specifications.py"
            ).read_bytes()
        ),
        "specification_inventory_sha256":
            sha(spec_file.read_bytes()),
        "review_queue_sha256":
            sha(queue_file.read_bytes()),
        "totals": dict(totals),
        "sample_results": dict(sampled),
        "structural_issue_counts": dict(issues),
        "fidelity_records_sha256": sha(
            (output / "fidelity_records.jsonl").read_bytes()
        ),
        "semantic_approvals_generated": 0,
        "semantic_validation_complete": False,
        "training_ready": False
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] All 2,564 source descriptions accounted for")
    print("[PASS] All 41,705 pair instances reconciled")
    print("[PASS] Independent 61-problem sample reproduced")

    if totals["structural_review"]:
        print("[REVIEW] Structural anomalies require inspection")
    else:
        print("[PASS] Full-corpus structural fidelity checks")

    print("[LIMITATION] Semantic completeness not certified")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in (
        "inventory", "review", "descriptions", "output"
    ):
        p.add_argument("--" + name, type=Path)

    p.add_argument("--self-test", action="store_true")

    a = p.parse_args()

    if a.self_test:
        self_test()
    else:
        args = vars(a)
        args.pop("self_test")

        if any(v is None for v in args.values()):
            p.error("All paths required")

        audit(**args)
