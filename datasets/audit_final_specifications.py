"""Audit specification identity, provenance and review eligibility."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def normalized_hash(text):
    return sha(" ".join(text.split()).encode("utf-8"))


def rank(seed, pid):
    return sha(f"{seed}:{pid}".encode("utf-8"))


def self_test():

    assert normalized_hash("a  b\nc") == \
        normalized_hash("a b c")

    assert normalized_hash("10^{8}") != \
        normalized_hash("108")

    assert normalized_hash("a_{i}") != \
        normalized_hash("ai")

    assert rank(2026, "p1") == rank(2026, "p1")
    assert rank(2026, "p1") != rank(2026, "p2")

    print("[PASS] Specification normalization tests")
    print("[PASS] Mathematical notation retained")
    print("[PASS] Deterministic review sampling")


def audit(specifications, quality, matched,
          protocol, descriptions, output, seed):

    qs = load(quality / "summary.json")
    ms = load(matched / "summary.json")
    ps = load(protocol / "summary.json")

    sf = specifications / "specifications.jsonl"
    mf = matched / "matched_groups.jsonl"

    assert sha(sf.read_bytes()) == qs["inventory_sha256"]

    assert sha(mf.read_bytes()) == \
        ms["file_hashes"]["matched_groups.jsonl"]

    assert sha((matched / "summary.json").read_bytes()) == \
        ps["matched_summary_sha256"]

    assert ps["selected_threshold_percent"] == 90

    selected = protocol / ps["selected_directory"]

    ss = load(selected / "summary.json")
    split_file = selected / "problem_splits.jsonl"

    assert sha(split_file.read_bytes()) == ss["split_sha256"]
    assert ss["balance_pass"] is True

    exclusion_file = protocol / "excluded_lexical_groups.json"

    assert sha(exclusion_file.read_bytes()) == \
        ps["excluded_groups_sha256"]

    excluded = {
        tuple(r) for r in load(exclusion_file)
    }

    assert len(excluded) == 99

    specs = {}

    for r in rows(sf):

        pid = r["problem_id"]
        assert pid not in specs
        specs[pid] = r

    assert len(specs) == 3707

    plan = {
        r["problem_id"]: r["roles"]
        for r in rows(split_file)
    }

    broad = []
    primary = []
    text_groups = []

    for r in rows(mf):

        key = (r["problem_id"], r["language"])

        if key in excluded:
            continue

        broad.append(r)

        if "B_text_candidate" in r["cohorts"]:

            text_groups.append(r)

            if max(
                r["max_code_tokens"],
                r["specification_tokens"]
            ) <= 8192:

                primary.append(r)

    assert len(broad) == 10805

    assert set(plan) == {
        r["problem_id"] for r in broad
    }

    expected = 5 * len(primary)

    assert expected == 41705

    test_total = 0

    for fold in ss["per_fold_pair_counts"]:

        c = fold["B_budget8192"]

        assert sum(c.values()) == expected
        test_total += c["test"]

    assert test_total == expected

    output.mkdir(parents=True, exist_ok=False)

    primary_by_problem = defaultdict(Counter)

    for r in primary:

        primary_by_problem[r["problem_id"]][
            r["language"]
        ] += 5

    text_pids = sorted({
        r["problem_id"] for r in text_groups
    })

    buckets = defaultdict(list)
    source_verified = 0

    for pid in text_pids:

        r = specs[pid]

        assert r["status"] == "candidate_text"

        assert set(r["flags"]) <= {
            "math_sup", "math_sub"
        }

        text = r["text"]

        assert text.strip()

        assert sha(text.encode("utf-8")) == \
            r["text_sha256"], pid

        source = descriptions / (pid + ".html")

        assert sha(source.read_bytes()) == \
            r["description_sha256"], pid

        source_verified += 1

        buckets[normalized_hash(text)].append(pid)

    duplicates = []

    with (output / "specification_overlap.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for h, pids in sorted(buckets.items()):

            if len(pids) < 2:
                continue

            crossing = [
                i for i in range(5)
                if len({plan[p][i] for p in pids}) > 1
            ]

            primary_pids = [
                p for p in pids
                if p in primary_by_problem
            ]

            primary_crossing = [
                i for i in range(5)
                if len({
                    plan[p][i] for p in primary_pids
                }) > 1
            ]

            record = {
                "normalized_text_sha256": h,
                "problem_ids": pids,
                "crossing_folds": crossing,
                "primary_problem_ids": primary_pids,
                "primary_crossing_folds": primary_crossing
            }

            duplicates.append(record)

            f.write(
                json.dumps(record, sort_keys=True) + "\n"
            )

    spec_lengths = {}

    for r in primary:

        pid = r["problem_id"]
        n = r["specification_tokens"]

        assert spec_lengths.setdefault(pid, n) == n

    strata = defaultdict(list)
    queue = []

    for pid, counts in sorted(primary_by_problem.items()):

        r = specs[pid]
        n = spec_lengths[pid]

        kana = bool(r["contains_japanese_kana"])

        length_band = (
            "up_to_512" if n <= 512 else
            "513_to_2048" if n <= 2048 else
            "over_2048"
        )

        stratum = (
            "kana_present" if kana else "kana_not_detected"
        ) + "/" + length_band

        strata[stratum].append(pid)

        queue.append({
            "problem_id": pid,
            "specification_tokens": n,
            "kana_detected": kana,
            "stratum": stratum,
            "flags": ";".join(r["flags"]),
            "pair_count_per_regime": sum(counts.values()),
            "languages": ";".join(sorted(counts)),
            "description_sha256": r["description_sha256"],
            "text_sha256": r["text_sha256"],
            "decision": "",
            "reviewer": "",
            "evidence": "",
            "notes": ""
        })

    selected_ids = set()
    sample_counts = {}

    for stratum, pids in sorted(strata.items()):

        ordered = sorted(
            pids, key=lambda p: (rank(seed, p), p)
        )

        sample = ordered[:12]

        selected_ids.update(sample)

        sample_counts[stratum] = {
            "population": len(pids),
            "sampled": len(sample)
        }

    for r in queue:
        r["selected_for_review"] = (
            r["problem_id"] in selected_ids
        )

    with (output / "review_queue.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:

        w = csv.DictWriter(
            f, fieldnames=list(queue[0])
        )

        w.writeheader()
        w.writerows(queue)

    with (output / "review_sample.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for pid in sorted(selected_ids):

            r = specs[pid]

            f.write(json.dumps({
                "problem_id": pid,
                "text": r["text"],
                "description_sha256": r["description_sha256"],
                "text_sha256": r["text_sha256"],
                "flags": r["flags"],
                "specification_tokens": spec_lengths[pid],
                "pair_counts": dict(primary_by_problem[pid])
            }, ensure_ascii=False) + "\n")

    per_language = Counter(
        r["language"] for r in primary
    )

    assert sum(
        r["pair_count_per_regime"] for r in queue
    ) == expected

    report = {
        "version": "1.0.0",
        "selected_jaccard_threshold": 0.90,
        "split_sha256": ss["split_sha256"],
        "specification_inventory_sha256": sha(sf.read_bytes()),
        "retained_broad_groups": len(broad),
        "primary_candidate_groups": len(primary),
        "primary_pairs_per_regime": expected,
        "primary_distinct_problems": len(primary_by_problem),
        "per_language_primary_groups": dict(per_language),
        "source_verified_text_problems": source_verified,
        "duplicate_specification_clusters": len(duplicates),
        "cross_partition_specification_clusters": sum(
            bool(r["crossing_folds"]) for r in duplicates
        ),
        "primary_cross_partition_specification_clusters": sum(
            bool(r["primary_crossing_folds"])
            for r in duplicates
        ),
        "review_seed": seed,
        "review_sample_size": len(selected_ids),
        "review_sampling": sample_counts,
        "automatic_semantic_approvals": 0,
        "semantic_validation_complete": False,
        "training_ready": False,
        "output_hashes": {
            p.name: sha(p.read_bytes())
            for p in sorted(output.iterdir())
            if p.is_file()
        }
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] Specification and split checksums verified")
    print("[PASS] Primary cohort counts reconciled")
    print("[PASS] Original description hashes verified")
    print("[PASS] Duplicate-specification audit completed")
    print("[PASS] Deterministic semantic-review queue generated")
    print("[PENDING] Actual semantic review decisions")

    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in (
        "specifications", "quality", "matched",
        "protocol", "descriptions", "output"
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
            p.error("All input and output paths required")

        audit(**args)
