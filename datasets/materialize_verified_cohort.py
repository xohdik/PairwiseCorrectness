"""Materialize the structurally verified provisional cohort."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from bs4 import BeautifulSoup

REGIMES = (1, 2, 3, 5)

LANGUAGES = (
    "c", "cpp", "java",
    "javascript", "python", "ruby"
)

TARGETS = {
    "train": 0.64,
    "validation": 0.16,
    "test": 0.20
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8"
    )


def deviation(counts):

    total = sum(counts.values())

    if not total:
        return 1.0

    return max(
        abs(counts.get(role, 0) / total - target) / target
        for role, target in TARGETS.items()
    )


def inspect_scripts(raw):

    soup = BeautifulSoup(
        raw.decode("utf-8-sig"), "html.parser"
    )

    results = []

    for tag in soup.find_all("script"):

        content = tag.get_text().strip()
        src = tag.get("src")
        kind = tag.get("type", "").lower()

        if kind.startswith("math/"):
            category = "embedded_math_review"

        elif src:
            category = "external_reference"

        elif content:
            category = "inline_content_review"

        else:
            category = "empty_script"

        results.append({
            "category": category,
            "src": src,
            "type": kind,
            "location": (
                "head" if tag.find_parent("head")
                else "outside_head"
            ),
            "inline_sha256": (
                hashlib.sha256(content.encode()).hexdigest()
                if content else None
            ),
            "inline_preview": content[:160]
        })

    return results


def self_test():

    assert deviation({
        "train": 64,
        "validation": 16,
        "test": 20
    }) < 1e-12

    scripts = inspect_scripts(
        b'<script src="math.js"></script>'
        b'<script type="math/tex">x^2</script>'
        b'<script>render()</script>'
    )

    assert [s["category"] for s in scripts] == [
        "external_reference",
        "embedded_math_review",
        "inline_content_review"
    ]

    print("[PASS] Balance calculation")
    print("[PASS] Script classification")


def build(audit, descriptions, output):

    matched = audit / "matched_pairs_20261203_193905"

    protocol = audit / "balanced_protocol_20261203_222529"

    split_root = (
        audit / "specification_aware_splits_20261204_071325"
    )

    review = (
        audit / "final_specification_audit_20261204_071114"
    )

    fidelity = (
        audit / "specification_fidelity_20261204_072246"
    )

    ms = load(matched / "summary.json")
    ps = load(protocol / "summary.json")
    ss = load(split_root / "summary.json")
    rs = load(review / "summary.json")
    fs = load(fidelity / "summary.json")

    for name, expected in ms["file_hashes"].items():
        assert sha(matched / name) == expected, name

    assert sha(matched / "summary.json") == \
        ps["matched_summary_sha256"]

    assert ss["selected_threshold_percent"] == 90

    selected = split_root / ss["selected_directory"]

    split_summary = load(selected / "summary.json")
    split_file = selected / "problem_splits.jsonl"

    assert sha(split_file) == split_summary["split_sha256"]
    assert split_summary["balance_pass"]
    assert split_summary["specification_crossings_after"] == 0

    exclusion_file = protocol / "excluded_lexical_groups.json"

    assert sha(exclusion_file) == ps["excluded_groups_sha256"]

    lexical_excluded = {
        tuple(x) for x in load(exclusion_file)
    }

    assert len(lexical_excluded) == 99

    fidelity_file = fidelity / "fidelity_records.jsonl"
    queue_file = review / "review_queue.csv"

    assert sha(fidelity_file) == fs["fidelity_records_sha256"]

    assert sha(queue_file) == fs["review_queue_sha256"]
    assert sha(queue_file) == rs["output_hashes"]["review_queue.csv"]

    assert fs["specification_inventory_sha256"] == \
        rs["specification_inventory_sha256"]

    fidelity_records = list(rows(fidelity_file))

    assert len(fidelity_records) == 2564

    by_problem = {
        r["problem_id"]: r for r in fidelity_records
    }

    assert len(by_problem) == 2564

    failed = {
        p for p, r in by_problem.items()
        if not r["structural_pass"]
    }

    assert len(failed) == 9

    assert sum(
        by_problem[p]["pair_count_per_regime"]
        for p in failed
    ) == 90

    plan = {
        r["problem_id"]: r
        for r in rows(split_file)
    }

    with queue_file.open(encoding="utf-8") as f:
        queue = list(csv.DictReader(f))

    assert {r["problem_id"] for r in queue} == set(by_problem)

    output.mkdir(parents=True, exist_ok=False)

    save(output / "excluded_structural_problems.json",
         sorted(failed))

    script_categories = Counter()
    script_sources = Counter()
    script_problems = set()
    script_review_problems = set()

    with (output / "script_inventory.jsonl").open("w") as f:

        for q in queue:

            pid = q["problem_id"]

            raw = (
                descriptions / (pid + ".html")
            ).read_bytes()

            assert hashlib.sha256(raw).hexdigest() == \
                q["description_sha256"], pid

            scripts = inspect_scripts(raw)

            assert len(scripts) == by_problem[pid][
                "element_counts"
            ]["scripts"], pid

            if pid in failed:
                continue

            if scripts:
                script_problems.add(pid)

            for item in scripts:

                script_categories[item["category"]] += 1

                if item["src"]:
                    script_sources[item["src"]] += 1

                if item["category"] in (
                    "embedded_math_review",
                    "inline_content_review"
                ):
                    script_review_problems.add(pid)

                f.write(json.dumps({
                    "problem_id": pid,
                    **item
                }, ensure_ascii=False) + "\n")

    groups = {}

    for r in rows(matched / "matched_groups.jsonl"):

        pid, lang = r["problem_id"], r["language"]
        key = (pid, lang)

        if key in lexical_excluded:
            continue

        if "B_text_candidate" not in r["cohorts"]:
            continue

        if max(
            r["max_code_tokens"],
            r["specification_tokens"]
        ) > 8192:
            continue

        if pid in failed:
            continue

        assert key not in groups

        assert by_problem[pid]["structural_pass"]

        groups[key] = {
            **r,
            "roles": plan[pid]["roles"],
            "component_id": plan[pid]["component_id"],
            "script_bearing": pid in script_problems,
            "inline_script_review": (
                pid in script_review_problems
            )
        }

    assert len(groups) == 8323

    assert len({p for p, _ in groups}) == 2555

    hashes = {}

    for key, r in groups.items():

        roles = tuple(r["roles"])

        assert len(roles) == 5
        assert roles.count("test") == 1

        for h in r["all_candidate_hashes"]:
            assert hashes.setdefault(h, roles) == roles

    # Verify that previously detected specification
    # overlaps remain grouped in the retained population.

    retained_pids = {p for p, _ in groups}

    for r in rows(review / "specification_overlap.jsonl"):

        roles = {
            tuple(plan[p]["roles"])
            for p in r["problem_ids"]
            if p in retained_pids
        }

        assert len(roles) <= 1

    with (output / "verified_groups.jsonl").open("w") as f:

        for key in sorted(groups):
            f.write(
                json.dumps(groups[key], sort_keys=True) + "\n"
            )

    reference = {}
    label_counts = {}
    fold_counts = None

    for k in REGIMES:

        seen = set()
        counts = defaultdict(Counter)
        labels = Counter()

        current_folds = [
            defaultdict(Counter) for _ in range(5)
        ]

        with (output / f"pairs_k{k}.jsonl").open("w") as f:

            for p in rows(matched / f"pairs_k{k}.jsonl"):

                key = (p["problem_id"], p["language"])

                if key not in groups:
                    continue

                g = groups[key]

                slot = (*key, p["slot"])

                assert slot not in seen
                assert 0 <= p["slot"] < 5

                seen.add(slot)

                assert p["reuse_limit"] == k

                assert {
                    p["left_sha256"],
                    p["right_sha256"]
                } <= set(g["all_candidate_hashes"])

                assert p["label"] in (0, 1)

                accepted = (
                    p["left_id"] if p["label"] == 0
                    else p["right_id"]
                )

                assert accepted == p["accepted_id"]

                comparison = (
                    p["wrong_answer_id"], p["label"]
                )

                if k == 1:
                    reference[slot] = comparison
                else:
                    assert reference[slot] == comparison

                counts[key][accepted] += 1
                labels[p["label"]] += 1

                for i, role in enumerate(g["roles"]):

                    current_folds[i]["all"][role] += 1

                    current_folds[i][key[1]][role] += 1

                f.write(json.dumps({
                    **p,
                    "fold_roles": g["roles"],
                    "component_id": g["component_id"],
                    "script_bearing": g["script_bearing"],
                    "inline_script_review":
                        g["inline_script_review"]
                }, sort_keys=True) + "\n")

        assert len(seen) == 41615
        assert set(counts) == set(groups)
        assert seen == set(reference)

        for key, c in counts.items():

            assert sum(c.values()) == 5
            assert max(c.values()) == k
            assert len(c) == math.ceil(5 / k)

        label_counts[str(k)] = dict(labels)

        if fold_counts is None:
            fold_counts = current_folds
        else:
            assert current_folds == fold_counts

        print(
            f"[PASS] k={k}: {len(seen)} pairs; "
            "reuse, orientation and membership verified"
        )

    assert all(
        label_counts[str(k)] == label_counts["1"]
        for k in REGIMES
    )

    per_language = Counter(
        lang for _, lang in groups
    )

    assert set(per_language) == set(LANGUAGES)

    balance = {
        lang: max(
            deviation(fold[lang])
            for fold in fold_counts
        )
        for lang in ("all", *LANGUAGES)
    }

    for lang in ("all", *LANGUAGES):

        expected = (
            41615 if lang == "all"
            else 5 * per_language[lang]
        )

        assert sum(
            fold[lang]["test"] for fold in fold_counts
        ) == expected

        for fold in fold_counts:
            assert sum(fold[lang].values()) == expected

    report = {
        "version": "1.0.0",
        "selected_jaccard_threshold": 0.90,
        "input_split_sha256": sha(split_file),
        "input_fidelity_summary_sha256":
            sha(fidelity / "summary.json"),
        "groups": len(groups),
        "problems": len(retained_pids),
        "pairs_per_regime": 41615,
        "excluded_structural_problems": len(failed),
        "excluded_structural_pairs": 90,
        "per_language_groups": dict(per_language),
        "label_counts": label_counts,
        "per_fold_pair_counts": [
            {k: dict(v) for k, v in fold.items()}
            for fold in fold_counts
        ],
        "maximum_relative_balance_deviation": balance,
        "balance_pass": all(
            d <= 0.10 for d in balance.values()
        ),
        "script_bearing_problems": len(script_problems),
        "inline_script_review_problems":
            len(script_review_problems),
        "script_categories": dict(script_categories),
        "script_reference_counts": dict(script_sources),
        "script_free_pairs_per_regime": 5 * sum(
            not g["script_bearing"]
            for g in groups.values()
        ),
        "exact_hash_split_pass": True,
        "detected_specification_overlap_split_pass": True,
        "split_assignments_changed": False,
        "semantic_certification": False,
        "training_ready": False,
        "file_hashes": {
            p.name: sha(p)
            for p in sorted(output.iterdir())
            if p.is_file()
        },
        "status": "structurally_verified_provisional_cohort"
    }

    save(output / "summary.json", report)

    print("\n===== COHORT REPORT =====")

    print(json.dumps(report, indent=2))

    print("[PASS] Nine anomalous specifications quarantined")
    print("[PASS] All six programming languages retained")
    print("[PASS] Existing partition assignments preserved")
    print("[PASS] Exact-code partition integrity")
    print("[PASS] Detected specification overlap control")

    if report["balance_pass"]:
        print("[PASS] Post-filter partition balance")
    else:
        print("[REVIEW] Post-filter balance requires attention")

    print("[PENDING] Script-content eligibility decision")
    print("[LIMITATION] Structural fidelity is not semantic certification")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--audit", type=Path)
    p.add_argument("--descriptions", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")

    a = p.parse_args()

    if a.self_test:
        self_test()
    else:
        if not all((a.audit, a.descriptions, a.output)):
            p.error("All input and output paths required")

        build(a.audit, a.descriptions, a.output)
