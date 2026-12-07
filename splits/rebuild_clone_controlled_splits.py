"""Rebuild partitions using exact and lexical overlap constraints."""

import argparse
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from build_grouped_splits import (
    components, make_plan, verify
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def check_files(root, hashes):
    for name, expected in hashes.items():
        assert sha(
            (root / name).read_bytes()
        ) == expected, name


def augment(groups, links):

    # Synthetic identifiers represent grouping constraints.
    # Original source hashes and manifests are not modified.

    result = [
        {
            **r,
            "all_candidate_hashes":
                list(r["all_candidate_hashes"])
        }
        for r in groups
    ]

    representative = {}

    for r in result:
        representative.setdefault(r["problem_id"], r)

    for i, problems in enumerate(links):

        key = "overlap_constraint:" + str(i)

        for pid in problems:
            representative[pid][
                "all_candidate_hashes"
            ].append(key)

    return result


def component_stats(groups):

    mapping = components(groups)

    sizes = Counter(mapping.values())
    group_sizes = Counter(
        mapping[r["problem_id"]] for r in groups
    )

    return {
        "components": len(sizes),
        "largest_component_problems": max(sizes.values()),
        "largest_component_groups": max(group_sizes.values()),
        "largest_component_group_fraction":
            max(group_sizes.values()) / len(groups),
        "components_over_10_problems":
            sum(v > 10 for v in sizes.values())
    }


def self_test():

    groups = [
        {
            "problem_id": f"p{i}",
            "all_candidate_hashes": [f"h{i}"],
            "language": "python",
            "cohorts": ["A_all_complete"]
        }
        for i in range(30)
    ]

    groups[1]["all_candidate_hashes"].append("h0")

    augmented = augment(
        groups, [("p1", "p2"), ("p2", "p3")]
    )

    c = components(augmented)

    assert len({c[f"p{i}"] for i in range(4)}) == 1
    assert len(groups[2]["all_candidate_hashes"]) == 1

    plan = make_plan(augmented, 2026)

    verify(augmented, plan)

    assert len({
        tuple(plan[f"p{i}"]["roles"])
        for i in range(4)
    }) == 1

    assert plan == make_plan(augmented, 2026)

    print("[PASS] Transitive overlap grouping")
    print("[PASS] Original group data unchanged")
    print("[PASS] Deterministic partition construction")


def build(matched, previous, normalized, near,
          output, seed):

    ms = load(matched / "summary.json")
    ps = load(previous / "summary.json")
    ns = load(normalized / "summary.json")
    cs = load(near / "summary.json")

    check_files(matched, ms["file_hashes"])
    check_files(normalized, ns["output_hashes"])
    check_files(near, cs["output_hashes"])

    assert sha(
        (previous / "problem_splits.jsonl").read_bytes()
    ) == ps["split_sha256"]

    assert sha(
        (matched / "summary.json").read_bytes()
    ) == ps["matched_summary_sha256"]

    assert sha(
        (normalized / "summary.json").read_bytes()
    ) == cs["normalized_summary_sha256"]

    assert (
        ps["split_sha256"]
        == ns["split_sha256"]
        == cs["split_sha256"]
    )

    assert (
        ms["candidate_pool_sha256"]
        == ns["candidate_pool_sha256"]
        == cs["candidate_pool_sha256"]
    )

    assert cs["shingle_width"] == 5
    assert cs["jaccard_threshold"] == 0.8

    groups = list(rows(
        matched / "matched_groups.jsonl"
    ))

    assert len(groups) == 10904

    owners = defaultdict(set)
    group_keys = set()

    for r in groups:

        key = (r["problem_id"], r["language"])

        assert key not in group_keys
        group_keys.add(key)

        for h in r["all_candidate_hashes"]:
            owners[(r["language"], h)].add(
                r["problem_id"]
            )

    original = {
        r["problem_id"]: r
        for r in rows(
            previous / "problem_splits.jsonl"
        )
    }

    assert len(original) == 3448

    verify(groups, original)

    # Normalized-code grouping constraints.

    norm_links = []
    norm_count = 0
    norm_crossing = 0

    for r in rows(
        normalized / "normalized_overlap.jsonl"
    ):

        norm_count += 1
        pids = set(r["problem_ids"])

        assert pids == {
            x["problem_id"] for x in r["records"]
        }

        for x in r["records"]:
            assert x["problem_id"] in owners[
                (r["language"], x["source_sha256"])
            ]

        crossing = [
            i for i in range(5)
            if len({
                original[p]["roles"][i]
                for p in pids
            }) > 1
        ]

        assert crossing == r["crossing_folds"]
        norm_crossing += bool(crossing)

        if len(pids) > 1:
            norm_links.append(tuple(sorted(pids)))

    assert norm_count == 279
    assert norm_crossing == 26

    # Near-duplicate grouping constraints.

    near_links = []
    seen_pairs = set()
    near_crossing = 0

    for name in sorted(cs["output_hashes"]):

        for r in rows(near / name):

            a = r["source_a_sha256"]
            b = r["source_b_sha256"]
            lang = r["language"]

            assert a != b

            key = (lang, *sorted((a, b)))

            assert key not in seen_pairs
            seen_pairs.add(key)

            assert set(r["problems_a"]) == owners[(lang, a)]
            assert set(r["problems_b"]) == owners[(lang, b)]

            pids = set(
                r["problems_a"] + r["problems_b"]
            )

            inter = r["intersection"]
            union = r["union"]

            assert 0 < inter <= union
            assert 5 * inter >= 4 * union
            assert len(pids) > 1
            assert abs(r["jaccard"] - inter / union) < 1e-12

            crossing = [
                i for i in range(5)
                if len({
                    original[p]["roles"][i]
                    for p in pids
                }) > 1
            ]

            assert crossing == r["crossing_folds"]

            near_crossing += bool(crossing)

            near_links.append((
                tuple(sorted(pids)), inter, union
            ))

    assert len(near_links) == 2390
    assert near_crossing == 2312

    print("[PASS] All overlap relationships verified")
    print("[PASS] Original crossing counts reproduced")

    # Track unresolved lexer records separately.

    lexical_groups = set()
    lexical_records = 0

    for r in rows(normalized / "lexical_issues.jsonl"):

        key = (r["problem_id"], r["language"])

        assert key in group_keys

        assert r["problem_id"] in owners[
            (r["language"], r["source_sha256"])
        ]

        lexical_records += 1
        lexical_groups.add(key)

    assert lexical_records == 129

    # Threshold sensitivity without repeating tokenization.

    sensitivity = {
        "exact_only": component_stats(groups),
        "exact_and_normalized": component_stats(
            augment(groups, norm_links)
        )
    }

    for threshold in (100, 95, 90, 85, 80):

        selected = [
            pids for pids, inter, union in near_links
            if 100 * inter >= threshold * union
        ]

        sensitivity[str(threshold / 100)] = {
            "near_duplicate_links": len(selected),
            **component_stats(
                augment(groups, norm_links + selected)
            )
        }

    print("\n===== COMPONENT SENSITIVITY =====")
    print(json.dumps(sensitivity, indent=2))

    # Use the conservative preselected 0.80 threshold.
    # Do not relax it silently if balancing is difficult.

    links = norm_links + [
        pids for pids, _, _ in near_links
    ]

    augmented = augment(groups, links)

    plan = make_plan(augmented, seed)

    counts = verify(augmented, plan)

    assert counts == verify(groups, plan)

    assert plan == make_plan(augmented, seed)

    # Explicitly verify each detected relationship.

    for pids in links:

        assert len({
            tuple(plan[p]["roles"])
            for p in pids
        }) == 1

    # Check broad cohort balance.
    # These tolerances are provisional feasibility criteria.

    balance = {}

    targets = {
        "train": 0.64,
        "validation": 0.16,
        "test": 0.20
    }

    for cohort in (
        "A_all_complete",
        "B_text_candidate",
        "B_budget8192",
        "D_code_spec512"
    ):

        deviations = []

        for fold in counts:

            c = fold[cohort]
            total = sum(c.values())

            for role, target in targets.items():

                fraction = c.get(role, 0) / total

                deviations.append(
                    abs(fraction - target) / target
                )

        balance[cohort] = max(deviations)

    balance_pass = all(
        balance[c] <= 0.10
        for c in (
            "A_all_complete",
            "B_budget8192"
        )
    )

    output.mkdir(parents=True, exist_ok=False)

    path = output / "problem_splits.jsonl"

    with path.open("w", encoding="utf-8") as f:

        for pid in sorted(plan):
            f.write(
                json.dumps(plan[pid], sort_keys=True) + "\n"
            )

    quarantine = output / "lexical_review_groups.json"

    quarantine.write_text(
        json.dumps(sorted(lexical_groups), indent=2) + "\n"
    )

    report = {
        "version": "1.0.0",
        "split_seed": seed,
        "outer_folds": 5,
        "inner_validation_bins": 5,
        "problems": len(plan),
        "components":
            sensitivity["0.8"]["components"],
        "largest_component_problems":
            sensitivity["0.8"]["largest_component_problems"],
        "matched_summary_sha256":
            ps["matched_summary_sha256"],
        "previous_split_sha256":
            ps["split_sha256"],
        "normalized_summary_sha256":
            sha((normalized / "summary.json").read_bytes()),
        "near_summary_sha256":
            sha((near / "summary.json").read_bytes()),
        "split_sha256": sha(path.read_bytes()),
        "lexical_review_groups_sha256":
            sha(quarantine.read_bytes()),
        "jaccard_threshold": 0.8,
        "shingle_width": 5,
        "normalized_cross_partition_before": norm_crossing,
        "normalized_cross_partition_after": 0,
        "near_cross_partition_before": near_crossing,
        "near_cross_partition_after": 0,
        "unresolved_lexical_records": lexical_records,
        "unresolved_lexical_groups": len(lexical_groups),
        "threshold_sensitivity": sensitivity,
        "per_fold_pair_counts": counts,
        "maximum_relative_balance_deviation": balance,
        "broad_cohort_balance_pass": balance_pass,
        "exact_hash_split_pass": True,
        "detected_lexical_overlap_split_pass": True,
        "semantic_equivalence_established": False,
        "training_ready": False,
        "status": "provisional_clone_controlled"
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print("\n===== FINAL REPORT =====")

    print(json.dumps({
        k: v for k, v in report.items()
        if k not in (
            "per_fold_pair_counts",
            "threshold_sensitivity"
        )
    }, indent=2))

    print("\n===== FOLD DISTRIBUTION =====")

    for i, c in enumerate(counts):
        print("Fold", i, {
            k: c[k] for k in (
                "A_all_complete",
                "B_text_candidate",
                "B_budget8192",
                "D_code_spec512"
            )
        })

    print("[PASS] Exact-code partition integrity")
    print("[PASS] Detected normalized overlaps grouped")
    print("[PASS] Detected near-duplicate relationships grouped")
    print("[PASS] Deterministic split reconstruction")

    if balance_pass:
        print("[PASS] Provisional broad-cohort balance")
    else:
        print("[REVIEW] Broad-cohort balance requires attention")

    print("[PENDING] Lexical anomaly and specification eligibility")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in (
        "matched", "previous",
        "normalized", "near", "output"
    ):
        p.add_argument("--" + name, type=Path)

    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--self-test", action="store_true")

    a = p.parse_args()

    if a.self_test:
        self_test()
    else:
        args = vars(a)
        args.pop("self_test")

        if any(v is None for v in args.values()):
            p.error("All input and output paths are required")

        build(**args)
