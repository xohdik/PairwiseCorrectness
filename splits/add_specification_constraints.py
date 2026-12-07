"""Add specification identity to existing overlap constraints."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from build_grouped_splits import make_plan, verify, components
from rebuild_clone_controlled_splits import augment
from select_balanced_protocol import balance

THRESHOLDS = (80, 85, 90, 95, 100)
LANGUAGES = ("c", "cpp", "java", "javascript", "python", "ruby")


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


def inherit(groups, previous):

    return [
        {
            **r,
            "all_candidate_hashes": [
                *r["all_candidate_hashes"],
                "inherited_component:" +
                previous[r["problem_id"]]["component_id"]
            ]
        }
        for r in groups
    ]


def crossings(plan, links):

    return sum(
        len({
            tuple(plan[p]["roles"]) for p in pids
        }) > 1
        for pids in links
    )


def self_test():

    groups = [
        {
            "problem_id": f"p{i}",
            "language": "python",
            "all_candidate_hashes": [f"h{i}"],
            "cohorts": ["A_all_complete"]
        }
        for i in range(30)
    ]

    previous = {
        r["problem_id"]: {
            "component_id": r["problem_id"]
        }
        for r in groups
    }

    previous["p1"]["component_id"] = "p0"

    linked = augment(
        inherit(groups, previous),
        [("p1", "p2")]
    )

    mapping = components(linked)

    assert mapping["p0"] == mapping["p2"]

    plan = make_plan(linked, 2026)

    verify(linked, plan)

    assert crossings(plan, [("p0", "p2")]) == 0

    assert len(groups[0]["all_candidate_hashes"]) == 1

    assert plan == make_plan(linked, 2026)

    print("[PASS] Inherited code constraints preserved")
    print("[PASS] Specification links grouped transitively")
    print("[PASS] Original groups unchanged")
    print("[PASS] Deterministic allocation")


def build(matched, protocol, specifications,
          near, descriptions, output, seed):

    ms = load(matched / "summary.json")
    ps = load(protocol / "summary.json")
    ss = load(specifications / "summary.json")
    ns = load(near / "summary.json")

    for root, hashes in (
        (matched, ms["file_hashes"]),
        (specifications, ss["output_hashes"]),
        (near, ns["output_hashes"])
    ):
        for name, expected in hashes.items():
            assert sha(root / name) == expected, name

    assert sha(matched / "summary.json") == \
        ps["matched_summary_sha256"]

    assert sha(near / "summary.json") == \
        ps["near_summary_sha256"]

    exclusions = protocol / "excluded_lexical_groups.json"

    assert sha(exclusions) == ps["excluded_groups_sha256"]

    excluded = {tuple(x) for x in load(exclusions)}

    assert len(excluded) == 99

    groups = [
        r for r in rows(matched / "matched_groups.jsonl")
        if (r["problem_id"], r["language"]) not in excluded
    ]

    assert len(groups) == 10805

    problem_ids = {r["problem_id"] for r in groups}

    owners = defaultdict(set)

    for r in groups:
        for h in r["all_candidate_hashes"]:
            owners[(r["language"], h)].add(r["problem_id"])

    specification_records = list(rows(
        specifications / "specification_overlap.jsonl"
    ))

    links = [
        tuple(sorted(r["problem_ids"]))
        for r in specification_records
    ]

    assert len(links) == ss["duplicate_specification_clusters"]

    assert all(
        len(pids) > 1 and set(pids) <= problem_ids
        for pids in links
    )

    original_dir = protocol / ps["selected_directory"]

    original_summary = load(original_dir / "summary.json")

    assert original_summary["split_sha256"] == ss["split_sha256"]

    original_path = original_dir / "problem_splits.jsonl"

    assert sha(original_path) == ss["split_sha256"]

    original_plan = {
        r["problem_id"]: r for r in rows(original_path)
    }

    assert crossings(original_plan, links) == \
        ss["cross_partition_specification_clusters"] == 101

    # Restrict residual similarity calculations to source
    # candidates actually present in retained groups.

    near_links = []

    for name in sorted(ns["output_hashes"]):

        for r in rows(near / name):

            lang = r["language"]

            a = owners.get((lang, r["source_a_sha256"]), set())
            b = owners.get((lang, r["source_b_sha256"]), set())

            if not a or not b or len(a | b) < 2:
                continue

            near_links.append((
                tuple(sorted(a | b)),
                r["intersection"],
                r["union"]
            ))

    output.mkdir(parents=True, exist_ok=False)

    reports = {}
    selected = None

    for threshold in THRESHOLDS:

        source = protocol / f"threshold_{threshold}"
        prior = load(source / "summary.json")
        path = source / "problem_splits.jsonl"

        assert sha(path) == prior["split_sha256"]

        assert prior["threshold"] == threshold / 100

        old_plan = {
            r["problem_id"]: r for r in rows(path)
        }

        assert set(old_plan) == problem_ids

        constrained = augment(
            inherit(groups, old_plan), links
        )

        plan = make_plan(constrained, seed)

        counts = verify(constrained, plan)

        assert counts == verify(groups, plan)
        assert plan == make_plan(constrained, seed)

        assert crossings(plan, links) == 0

        # Independently check retained near-duplicate relations.

        for pids, inter, union in near_links:

            if 100 * inter >= threshold * union:
                assert crossings(plan, [pids]) == 0

        for fold in counts:

            assert sum(
                fold["A_all_complete"].values()
            ) == 54025

            assert sum(
                fold["B_budget8192"].values()
            ) == 41705

        checked = [
            "A_all_complete",
            "B_text_candidate",
            "B_budget8192"
        ] + [
            "B_budget8192/" + lang for lang in LANGUAGES
        ]

        deviations = {
            c: balance(counts, c) for c in checked
        }

        feasible = all(
            v <= ps["relative_balance_tolerance"]
            for v in deviations.values()
        )

        sizes = Counter(
            plan[r["problem_id"]]["component_id"]
            for r in groups
        )

        dest = output / f"threshold_{threshold}"
        dest.mkdir()

        split_file = dest / "problem_splits.jsonl"

        with split_file.open("w", encoding="utf-8") as f:

            for pid in sorted(plan):

                f.write(
                    json.dumps(plan[pid], sort_keys=True)
                    + "\n"
                )

        report = {
            "threshold": threshold / 100,
            "groups": len(groups),
            "components": len(sizes),
            "largest_component_groups": max(sizes.values()),
            "balance_pass": feasible,
            "maximum_relative_balance_deviation": deviations,
            "specification_crossings_after": 0,
            "residual_candidate_similarity_at_080":
                crossings(plan, [
                    pids for pids, _, _ in near_links
                ]),
            "split_sha256": sha(split_file),
            "per_fold_pair_counts": counts,
            "training_ready": False
        }

        save(dest / "summary.json", report)

        reports[str(threshold)] = {
            k: v for k, v in report.items()
            if k != "per_fold_pair_counts"
        }

        if feasible and selected is None:
            selected = threshold

        print(
            f"Threshold {threshold/100:.2f}: "
            f"balance={feasible}, "
            f"maximum deviation={max(deviations.values()):.4f}, "
            f"largest component={max(sizes.values())}, "
            f"specification crossings=0",
            flush=True
        )

    # Package actual source evidence for the selected
    # semantic-review sample; no approval is generated.

    sample = list(rows(
        specifications / "review_sample.jsonl"
    ))

    assert len(sample) == ss["review_sample_size"] == 61

    assert len({r["problem_id"] for r in sample}) == 61

    bundle = output / "semantic_review_bundle.zip"

    with zipfile.ZipFile(
        bundle, "x", compression=zipfile.ZIP_DEFLATED
    ) as z:

        for name in (
            "review_sample.jsonl",
            "review_queue.csv",
            "summary.json"
        ):
            z.write(specifications / name, name)

        for r in sample:

            pid = r["problem_id"]
            path = descriptions / (pid + ".html")

            assert sha(path) == r["description_sha256"]

            assert hashlib.sha256(
                r["text"].encode("utf-8")
            ).hexdigest() == r["text_sha256"]

            z.write(path, f"original_html/{pid}.html")

    with zipfile.ZipFile(bundle) as z:

        assert z.testzip() is None

        assert sum(
            name.startswith("original_html/")
            for name in z.namelist()
        ) == 61

    report = {
        "version": "1.0.0",
        "split_seed": seed,
        "previous_selected_threshold_percent":
            ps["selected_threshold_percent"],
        "selected_threshold_percent": selected,
        "selected_directory": (
            f"threshold_{selected}"
            if selected is not None else None
        ),
        "retained_groups": len(groups),
        "broad_pairs_per_regime": 54025,
        "primary_candidate_pairs_per_regime": 41705,
        "specification_crossings_before": 101,
        "specification_crossings_after": 0,
        "review_sample_size": len(sample),
        "review_bundle_sha256": sha(bundle),
        "threshold_reports": reports,
        "automatic_semantic_approvals": 0,
        "semantic_validation_complete": False,
        "training_ready": False
    }

    save(output / "summary.json", report)

    print(json.dumps({
        k: v for k, v in report.items()
        if k != "threshold_reports"
    }, indent=2))

    if selected is None:
        print("[REVIEW] No balanced threshold identified")
    else:
        print("[PASS] Balanced specification-aware protocol")

    print("[PASS] Inherited code grouping preserved")
    print("[PASS] Detected specification overlaps grouped")
    print("[PASS] Candidate cohort counts unchanged")
    print("[PASS] Review bundle integrity verified")
    print("[PENDING] Semantic review decisions")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in (
        "matched", "protocol", "specifications",
        "near", "descriptions", "output"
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
