"""Select a feasible clone-control protocol before model evaluation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from build_grouped_splits import components, make_plan, verify
from rebuild_clone_controlled_splits import augment

THRESHOLDS = (80, 85, 90, 95, 100)

TARGETS = {
    "train": 0.64,
    "validation": 0.16,
    "test": 0.20
}

TOLERANCE = 0.10

LANGUAGES = (
    "c", "cpp", "java",
    "javascript", "python", "ruby"
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8"
    )


def check_files(root, hashes):
    for name, expected in hashes.items():
        assert sha(root / name) == expected, name


def balance(counts, cohort):

    deviations = []

    for fold in counts:

        c = fold.get(cohort, {})
        total = sum(c.values())

        if not total:
            return 1.0

        for role, target in TARGETS.items():
            actual = c.get(role, 0) / total
            deviations.append(
                abs(actual - target) / target
            )

    return max(deviations)


def restrict_components(groups, full_mapping, excluded):

    # Preserve relationships through excluded groups.
    # Do not split a component simply because an intermediate
    # program is absent from the experimental cohort.

    retained = []

    for r in groups:

        key = (r["problem_id"], r["language"])

        if key in excluded:
            continue

        retained.append({
            **r,
            "all_candidate_hashes": [
                *r["all_candidate_hashes"],
                "component_constraint:" +
                full_mapping[r["problem_id"]]
            ]
        })

    return retained


def residual_crossings(plan, links):

    counts = Counter()

    for pids in links:

        present = [p for p in pids if p in plan]

        if len(present) < 2:
            continue

        crossing = False
        train_test = False

        for i in range(5):

            roles = {
                plan[p]["roles"][i] for p in present
            }

            if len(roles) > 1:
                crossing = True
                counts[f"fold_{i}"] += 1

            if {"train", "test"} <= roles:
                train_test = True

        counts["any_cross_partition"] += crossing
        counts["any_train_test"] += train_test

    return dict(counts)


def self_test():

    assert balance([
        {"A": {
            "train": 64,
            "validation": 16,
            "test": 20
        }}
    ], "A") < 1e-12

    assert balance([
        {"A": {
            "train": 60,
            "validation": 10,
            "test": 30
        }}
    ], "A") > TOLERANCE

    groups = [
        {
            "problem_id": f"p{i}",
            "language": "python",
            "all_candidate_hashes": [f"h{i}"]
        }
        for i in range(3)
    ]

    mapping = components(
        augment(groups, [
            ("p0", "p1"),
            ("p1", "p2")
        ])
    )

    retained = restrict_components(
        groups, mapping, {("p1", "python")}
    )

    c = components(retained)

    assert c["p0"] == c["p2"]
    assert len(retained) == 2
    assert len(groups[0]["all_candidate_hashes"]) == 1

    print("[PASS] Balance calculation")
    print("[PASS] Transitive constraints survive exclusion")
    print("[PASS] Original groups unchanged")


def build(matched, normalized, near, clone, output, seed):

    ms = load(matched / "summary.json")
    ns = load(normalized / "summary.json")
    cs = load(near / "summary.json")
    old = load(clone / "summary.json")

    check_files(matched, ms["file_hashes"])
    check_files(normalized, ns["output_hashes"])
    check_files(near, cs["output_hashes"])

    assert sha(matched / "summary.json") == \
        old["matched_summary_sha256"]

    assert sha(normalized / "summary.json") == \
        old["normalized_summary_sha256"]

    assert sha(near / "summary.json") == \
        old["near_summary_sha256"]

    assert sha(clone / "problem_splits.jsonl") == \
        old["split_sha256"]

    assert sha(clone / "lexical_review_groups.json") == \
        old["lexical_review_groups_sha256"]

    assert cs["jaccard_threshold"] == 0.8
    assert cs["shingle_width"] == 5
    assert old["training_ready"] is False

    groups = list(rows(matched / "matched_groups.jsonl"))

    assert len(groups) == 10904

    excluded = {
        tuple(r)
        for r in load(clone / "lexical_review_groups.json")
    }

    keys = {
        (r["problem_id"], r["language"])
        for r in groups
    }

    assert len(excluded) == 99
    assert excluded <= keys

    norm_links = [
        tuple(sorted(r["problem_ids"]))
        for r in rows(
            normalized / "normalized_overlap.jsonl"
        )
        if len(r["problem_ids"]) > 1
    ]

    near_links = []

    for name in sorted(cs["output_hashes"]):

        for r in rows(near / name):

            pids = tuple(sorted(set(
                r["problems_a"] + r["problems_b"]
            )))

            inter = r["intersection"]
            union = r["union"]

            assert 5 * inter >= 4 * union
            assert len(pids) > 1

            near_links.append((pids, inter, union))

    assert len(norm_links) == 28
    assert len(near_links) == 2390

    output.mkdir(parents=True, exist_ok=False)

    save(
        output / "excluded_lexical_groups.json",
        sorted(excluded)
    )

    reports = {}
    selected = None

    for threshold in THRESHOLDS:

        links = norm_links + [
            pids for pids, inter, union in near_links
            if 100 * inter >= threshold * union
        ]

        mapping = components(augment(groups, links))

        retained = restrict_components(
            groups, mapping, excluded
        )

        assert len(retained) == 10805

        plan = make_plan(retained, seed)
        counts = verify(retained, plan)

        assert plan == make_plan(retained, seed)

        # Check all selected grouping constraints.
        # The same relation may contain excluded problems.

        for pids in links:

            roles = {
                tuple(plan[p]["roles"])
                for p in pids if p in plan
            }

            assert len(roles) <= 1

        # Balance gates are defined before model evaluation.

        checked_cohorts = [
            "A_all_complete",
            "B_text_candidate",
            "B_budget8192"
        ] + [
            "B_budget8192/" + lang
            for lang in LANGUAGES
        ]

        deviations = {
            c: balance(counts, c)
            for c in checked_cohorts
        }

        feasible = all(
            d <= TOLERANCE
            for d in deviations.values()
        )

        strict512 = {
            c: balance(counts, c)
            for c in ["D_code_spec512"] + [
                "D_code_spec512/" + lang
                for lang in LANGUAGES
            ]
        }

        residual = residual_crossings(
            plan, [pids for pids, _, _ in near_links]
        )

        component_sizes = Counter(
            r["component_id"] for r in plan.values()
        )

        component_groups = Counter(
            plan[r["problem_id"]]["component_id"]
            for r in retained
        )

        tag = str(threshold)

        destination = output / ("threshold_" + tag)
        destination.mkdir()

        path = destination / "problem_splits.jsonl"

        with path.open("w", encoding="utf-8") as f:

            for pid in sorted(plan):
                f.write(
                    json.dumps(plan[pid], sort_keys=True)
                    + "\n"
                )

        report = {
            "threshold": threshold / 100,
            "groups": len(retained),
            "problems": len(plan),
            "components": len(component_sizes),
            "largest_component_problems":
                max(component_sizes.values()),
            "largest_component_groups":
                max(component_groups.values()),
            "largest_component_group_fraction":
                max(component_groups.values()) / len(retained),
            "maximum_relative_balance_deviation":
                deviations,
            "strict512_balance_diagnostic": strict512,
            "balance_pass": feasible,
            "selected_overlap_constraints_pass": True,
            "residual_similarity_at_080": residual,
            "per_fold_pair_counts": counts,
            "split_sha256": sha(path),
            "training_ready": False
        }

        save(destination / "summary.json", report)

        reports[tag] = {
            k: v for k, v in report.items()
            if k != "per_fold_pair_counts"
        }

        if feasible and selected is None:
            selected = tag

        print(
            f"Threshold {threshold / 100:.2f}: "
            f"balance={feasible}, "
            f"largest component="
            f"{report['largest_component_problems']}, "
            f"maximum deviation="
            f"{max(deviations.values()):.4f}, "
            f"residual 0.80 crossing pairs="
            f"{residual.get('any_cross_partition', 0)}",
            flush=True
        )

    report = {
        "version": "1.0.0",
        "split_seed": seed,
        "threshold_selection_policy":
            "Lowest tested threshold passing all balance gates",
        "relative_balance_tolerance": TOLERANCE,
        "partition_targets": TARGETS,
        "excluded_lexical_groups": len(excluded),
        "retained_groups": len(groups) - len(excluded),
        "pairs_per_regime_broad_cohort":
            5 * (len(groups) - len(excluded)),
        "selected_threshold_percent": (
            int(selected) if selected is not None else None
        ),
        "selected_directory": (
            "threshold_" + selected
            if selected is not None else None
        ),
        "matched_summary_sha256":
            sha(matched / "summary.json"),
        "normalized_summary_sha256":
            sha(normalized / "summary.json"),
        "near_summary_sha256":
            sha(near / "summary.json"),
        "excluded_groups_sha256":
            sha(output / "excluded_lexical_groups.json"),
        "threshold_reports": reports,
        "model_results_used_for_selection": False,
        "semantic_validation_complete": False,
        "training_ready": False
    }

    save(output / "summary.json", report)

    print("\n===== PROTOCOL SELECTION =====")

    print(json.dumps({
        k: v for k, v in report.items()
        if k != "threshold_reports"
    }, indent=2))

    if selected is None:

        print("[REVIEW] No threshold satisfies balance gates")

    else:

        chosen = load(
            output / ("threshold_" + selected) / "summary.json"
        )

        print("[PASS] Feasible threshold identified")

        print("\n===== SELECTED FOLD DISTRIBUTION =====")

        for i, fold in enumerate(
            chosen["per_fold_pair_counts"]
        ):

            print(
                "Fold", i,
                fold["A_all_complete"],
                fold["B_budget8192"]
            )

    print("[PASS] All threshold alternatives preserved")
    print("[PASS] No predictive results used for selection")
    print("[PENDING] Semantic specification validation")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in (
        "matched", "normalized", "near", "clone", "output"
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
            p.error("All paths required")

        build(**args)
