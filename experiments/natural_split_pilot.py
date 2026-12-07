"""Repeated natural partition contamination experiments."""
import os as _pairwise_os

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import controlled_leakage_pilot as base


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

REUSE = (1, 2, 3, 5)

SEEDS = (42, 123, 456, 789, 2026)

PROTOCOLS = ("pair", "problem", "component")

N_TRAIN = 24895
N_EVAL = 6250
N_TOTAL = N_TRAIN + N_EVAL


def key(r):

    return (
        r["problem_id"],
        r["language"],
        r["slot"]
    )


def load_population(k):

    summary = base.load(
        base.DATASET / "summary.json"
    )

    path = base.DATASET / f"pairs_k{k}.jsonl"

    assert base.file_sha(path) == (
        summary["file_hashes"][path.name]
    )

    result = []

    skipped = 0

    for r in base.rows(path):

        role = r["fold_roles"][0]

        if role == "test":

            skipped += 1
            continue

        assert role in (
            "train", "validation"
        )

        assert r["reuse_limit"] == k

        result.append(r)

    result.sort(key=key)

    assert len(result) == N_TOTAL
    assert skipped == 7905

    assert len({
        key(r) for r in result
    }) == N_TOTAL

    assert len({
        r["pair_id"] for r in result
    }) == N_TOTAL

    return result


def load_all():

    populations = {
        k: load_population(k)
        for k in REUSE
    }

    reference = populations[1]

    for k in REUSE:

        current = populations[k]

        assert [
            key(r) for r in current
        ] == [
            key(r) for r in reference
        ]

        assert [
            r["component_id"]
            for r in current
        ] == [
            r["component_id"]
            for r in reference
        ]

        assert [
            r["wrong_answer_id"]
            for r in current
        ] == [
            r["wrong_answer_id"]
            for r in reference
        ]

        assert [
            r["fold_roles"][0]
            for r in current
        ] == [
            r["fold_roles"][0]
            for r in reference
        ]

    print(
        "[PASS] All four populations aligned",
        flush=True
    )

    return populations


def population_identity(records):

    return base.sha(
        json.dumps(
            [
                key(r) for r in records
            ],
            separators=(",", ":")
        ).encode()
    )


def group_field(protocol):

    return {
        "problem": "problem_id",
        "component": "component_id"
    }[protocol]


def exact_group_subset(groups, seed):

    """
    Seeded group order and exact-size subset sum.

    Groups are indivisible. All group sizes
    must be multiples of five.

    This is a randomized feasible-subset
    procedure, not uniform sampling over
    all possible grouped partitions.
    """

    entries = sorted(groups)

    rng = random.Random(seed)

    rng.shuffle(entries)

    target = N_EVAL // 5

    reachable = 1

    mask = (1 << (target + 1)) - 1

    parent = {}

    for g in entries:

        assert len(groups[g]) % 5 == 0

        size = len(groups[g]) // 5

        if size > target:

            continue

        shifted = (
            reachable << size
        ) & mask

        new = shifted & ~reachable

        while new:

            bit = new & -new

            s = bit.bit_length() - 1

            assert s not in parent

            parent[s] = (
                s - size, g
            )

            new ^= bit

        reachable |= shifted

        if reachable & (1 << target):

            break

    assert reachable & (1 << target), (
        "Exact grouped evaluation size infeasible"
    )

    selected = set()

    remaining = target

    while remaining:

        previous, g = parent[remaining]

        assert g not in selected

        selected.add(g)

        remaining = previous

    indices = sorted(
        i
        for g in selected
        for i in groups[g]
    )

    assert len(indices) == N_EVAL

    return indices


def make_split(records, protocol, seed):

    if protocol == "pair":

        rng = random.Random(seed)

        evaluation = sorted(
            rng.sample(
                range(N_TOTAL), N_EVAL
            )
        )

    else:

        field = group_field(protocol)

        groups = defaultdict(list)

        for i, r in enumerate(records):

            groups[r[field]].append(i)

        evaluation = exact_group_subset(
            groups, seed
        )

    selected = set(evaluation)

    training = [
        i for i in range(N_TOTAL)
        if i not in selected
    ]

    assert len(training) == N_TRAIN
    assert len(evaluation) == N_EVAL

    assert not set(training).intersection(
        evaluation
    )

    assert set(training).union(
        evaluation
    ) == set(range(N_TOTAL))

    if protocol != "pair":

        field = group_field(protocol)

        assert not {
            records[i][field]
            for i in training
        }.intersection(
            records[i][field]
            for i in evaluation
        )

    return training, evaluation


def split_path(root, protocol, seed):

    return (
        root / "splits"
        / f"{protocol}_{seed}.json"
    )


def arm_path(root, k, protocol, seed):

    return (
        root / "arms" / f"k{k}"
        / protocol / f"seed{seed}"
    )


def partition(records, split):

    assert split["population_sha256"] == (
        population_identity(records)
    )

    train = [
        records[i]
        for i in split["training_indices"]
    ]

    evaluation = [
        records[i]
        for i in split["evaluation_indices"]
    ]

    assert len(train) == N_TRAIN
    assert len(evaluation) == N_EVAL

    assert not {
        r["pair_id"] for r in train
    }.intersection(
        r["pair_id"] for r in evaluation
    )

    assert all(
        r["fold_roles"][0] != "test"
        for r in train + evaluation
    )

    return train, evaluation


def unordered_pair(r):

    return tuple(sorted(
        base.hashes(r)
    ))


def audit(train, evaluation, protocol):

    records, observed = base.exposure(
        train, evaluation
    )

    training_pairs = {
        unordered_pair(r)
        for r in train
    }

    eval_pairs = [
        unordered_pair(r)
        for r in evaluation
    ]

    duplicate_count = sum(
        p in training_pairs
        for p in eval_pairs
    )

    observed["duplicate_pair_seen"] = (
        duplicate_count / len(evaluation)
    )

    assert duplicate_count == 0

    if protocol == "problem":

        assert observed[
            "same_problem_seen"
        ] == 0

    if protocol == "component":

        for field in (
            "any_code_seen",
            "same_problem_seen",
            "same_component_seen",
            "same_specification_seen"
        ):

            assert observed[field] == 0, field

    train_labels = Counter(
        str(r["label"]) for r in train
    )

    eval_labels = Counter(
        str(r["label"]) for r in evaluation
    )

    train_languages = Counter(
        r["language"] for r in train
    )

    eval_languages = Counter(
        r["language"] for r in evaluation
    )

    counts = {
        "training_labels": dict(train_labels),
        "evaluation_labels": dict(eval_labels),
        "training_languages":
            dict(train_languages),
        "evaluation_languages":
            dict(eval_languages),
        "training_problems": len({
            r["problem_id"] for r in train
        }),
        "evaluation_problems": len({
            r["problem_id"] for r in evaluation
        }),
        "training_components": len({
            r["component_id"] for r in train
        }),
        "evaluation_components": len({
            r["component_id"] for r in evaluation
        })
    }

    return records, observed, counts


def conditions():

    return [
        (k, protocol, seed)
        for k in REUSE
        for protocol in PROTOCOLS
        for seed in SEEDS
    ]


def prepare(root):

    populations = load_all()

    reference = populations[1]

    (root / "splits").mkdir(
        parents=True,
        exist_ok=False
    )

    designs = []

    for protocol in PROTOCOLS:

        for seed in SEEDS:

            train, evaluation = make_split(
                reference,
                protocol,
                seed
            )

            manifest = {
                "protocol": protocol,
                "split_seed": seed,
                "population_sha256":
                    population_identity(reference),
                "training_indices": train,
                "evaluation_indices": evaluation,
                "test_included": False
            }

            path = split_path(
                root, protocol, seed
            )

            base.save(path, manifest)

            designs.append({
                "protocol": protocol,
                "split_seed": seed,
                "sha256": base.file_sha(path)
            })

    assert len(designs) == 15

    base.save(
        root / "split_inventory.json",
        designs
    )

    reports = []

    for k, protocol, seed in conditions():

        path = split_path(
            root, protocol, seed
        )

        split = base.load(path)

        train, evaluation = partition(
            populations[k],
            split
        )

        _, observed, counts = audit(
            train, evaluation, protocol
        )

        report = {
            "reuse_limit": k,
            "protocol": protocol,
            "split_seed": seed,
            "training_pairs": len(train),
            "evaluation_pairs": len(evaluation),
            "observed_exposure": observed,
            "partition_counts": counts,
            "split_sha256": base.file_sha(path),
            "test_evaluated": False
        }

        reports.append(report)

        print(
            f"k={k} {protocol:10s} "
            f"seed={seed:4d} "
            f"code={observed['any_code_seen']:.4f} "
            f"problem={observed['same_problem_seen']:.4f} "
            f"spec={observed['same_specification_seen']:.4f}",
            flush=True
        )

    assert len(reports) == 60

    base.save(
        root / "design_audit.json",
        reports
    )

    print("[PASS] All 15 partition manifests created")
    print("[PASS] All 60 partition conditions audited")
    print("[PASS] Exact training/evaluation sizes")
    print("[PASS] No exact duplicate-pair overlap")
    print("[PASS] Component isolation checks")
    print("[PASS] Reserved test population excluded")


def load_verified_split(root, protocol, seed):

    path = split_path(
        root, protocol, seed
    )

    inventory = base.load(
        root / "split_inventory.json"
    )

    matches = [
        r for r in inventory
        if r["protocol"] == protocol
        and r["split_seed"] == seed
    ]

    assert len(matches) == 1

    assert base.file_sha(path) == (
        matches[0]["sha256"]
    )

    split = base.load(path)

    assert split["protocol"] == protocol
    assert split["split_seed"] == seed
    assert split["test_included"] is False

    return split, matches[0]["sha256"]


def tie_neutral_accuracy(y, probability):

    pred = (probability > 0.5).astype(int)

    tied = probability == 0.5

    return float(
        (
            np.sum((pred == y) & ~tied)
            + 0.5 * np.sum(tied)
        ) / len(y)
    )


def run_arm(
    root, populations, sources,
    k, protocol, seed
):

    started = time.perf_counter()

    split, split_sha = load_verified_split(
        root, protocol, seed
    )

    train, evaluation = partition(
        populations[k], split
    )

    exposure_records, observed, counts = audit(
        train, evaluation, protocol
    )

    y = np.asarray([
        r["label"] for r in evaluation
    ])

    path = arm_path(
        root, k, protocol, seed
    )

    path.mkdir(
        parents=True,
        exist_ok=False
    )

    tfidf = base.train_tfidf(
        train, evaluation, sources
    )

    entity = base.entity_baseline(
        train, evaluation
    )

    probabilities = {
        "TFIDF": tfidf,
        "Entity": entity
    }

    metrics = {}

    for name, p in probabilities.items():

        assert len(p) == N_EVAL
        assert np.isfinite(p).all()
        assert np.all(p >= 0)
        assert np.all(p <= 1)

        metrics[name] = base.metrics(y, p)

        metrics[name][
            "tie_neutral_accuracy"
        ] = tie_neutral_accuracy(y, p)

    pred_path = path / "predictions.jsonl"

    with pred_path.open(
        "w", encoding="utf-8"
    ) as f:

        for i, (r, exposure) in enumerate(
            zip(evaluation, exposure_records)
        ):

            record = {
                **exposure,
                "problem_id": r["problem_id"],
                "component_id": r["component_id"],
                "language": r["language"],
                "slot": r["slot"],
                "label": r["label"],
                "tfidf_probability":
                    float(tfidf[i]),
                "entity_probability":
                    float(entity[i]),
                "role":
                    "development_evaluation"
            }

            f.write(json.dumps(
                record, sort_keys=True
            ) + "\n")

    manifest_path = path / "arm_manifest.json"

    base.save(manifest_path, {
        "training_pair_ids": [
            r["pair_id"] for r in train
        ],
        "evaluation_pair_ids": [
            r["pair_id"] for r in evaluation
        ],
        "split_sha256": split_sha
    })

    report = {
        "reuse_limit": k,
        "protocol": protocol,
        "split_seed": seed,
        "classifier_seed": 42,
        "training_pairs": len(train),
        "evaluation_pairs": len(evaluation),
        "observed_exposure": observed,
        "partition_counts": counts,
        "metrics": metrics,
        "split_sha256": split_sha,
        "arm_manifest_sha256":
            base.file_sha(manifest_path),
        "prediction_sha256":
            base.file_sha(pred_path),
        "elapsed_seconds":
            time.perf_counter() - started,
        "test_evaluated": False
    }

    base.save(path / "summary.json", report)

    print(
        f"[PASS] k={k} {protocol:10s} "
        f"seed={seed:4d} "
        f"rho={observed['any_code_seen']:.4f} "
        f"TFIDF={metrics['TFIDF']['macro_f1']:.4f} "
        f"Entity={metrics['Entity']['macro_f1']:.4f}",
        flush=True
    )


def worker(root, worker_id):

    populations = load_all()

    sources, roles = (
        base.load_source_inventory()
    )

    for k in REUSE:

        for r in populations[k]:

            for h in base.hashes(r):

                assert h in sources

                assert roles[h] == (
                    r["fold_roles"][0]
                )

    print(
        "[PASS] All development sources aligned",
        flush=True
    )

    assigned = conditions()[worker_id::2]

    assert len(assigned) == 30

    for k, protocol, seed in assigned:

        run_arm(
            root, populations, sources,
            k, protocol, seed
        )

    print(
        f"[PASS] Worker {worker_id}: "
        "30 conditions completed"
    )


def verify_arm(root, populations, k, protocol, seed):

    path = arm_path(
        root, k, protocol, seed
    )

    report = base.load(
        path / "summary.json"
    )

    assert report["reuse_limit"] == k
    assert report["protocol"] == protocol
    assert report["split_seed"] == seed
    assert report["test_evaluated"] is False

    split, split_sha = load_verified_split(
        root, protocol, seed
    )

    assert split_sha == report["split_sha256"]

    train, evaluation = partition(
        populations[k], split
    )

    exposure_records, observed, counts = audit(
        train, evaluation, protocol
    )

    assert report["observed_exposure"] == observed

    assert report["partition_counts"] == counts

    manifest_path = path / "arm_manifest.json"

    assert base.file_sha(manifest_path) == (
        report["arm_manifest_sha256"]
    )

    manifest = base.load(manifest_path)

    assert manifest["split_sha256"] == split_sha

    assert manifest["training_pair_ids"] == [
        r["pair_id"] for r in train
    ]

    assert manifest["evaluation_pair_ids"] == [
        r["pair_id"] for r in evaluation
    ]

    pred_path = path / "predictions.jsonl"

    assert base.file_sha(pred_path) == (
        report["prediction_sha256"]
    )

    predictions = list(base.rows(pred_path))

    assert len(predictions) == N_EVAL

    for r, p, exposure in zip(
        evaluation,
        predictions,
        exposure_records
    ):

        for field in (
            "pair_id", "label", "problem_id",
            "component_id", "language", "slot"
        ):

            assert r[field] == p[field]

        for field, value in exposure.items():

            assert p[field] == value

    y = np.asarray([
        r["label"] for r in evaluation
    ])

    for name, field in (
        ("TFIDF", "tfidf_probability"),
        ("Entity", "entity_probability")
    ):

        p = np.asarray([
            r[field] for r in predictions
        ])

        computed = base.metrics(y, p)

        computed["tie_neutral_accuracy"] = (
            tie_neutral_accuracy(y, p)
        )

        for field, value in computed.items():

            assert abs(
                value
                - report["metrics"][name][field]
            ) <= 1e-10

    return report


def describe(values):

    values = np.asarray(
        values, dtype=float
    )

    return {
        "mean": float(values.mean()),
        "sample_sd": float(
            values.std(ddof=1)
        ),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "values": values.tolist()
    }


def compare(root):

    populations = load_all()

    reports = [
        verify_arm(
            root, populations,
            k, protocol, seed
        )
        for k, protocol, seed in conditions()
    ]

    assert len(reports) == 60

    results = []

    for k in REUSE:

        print(f"\n===== REUSE LIMIT {k} =====")

        for protocol in PROTOCOLS:

            selected = [
                r for r in reports
                if r["reuse_limit"] == k
                and r["protocol"] == protocol
            ]

            assert [
                r["split_seed"]
                for r in selected
            ] == list(SEEDS)

            row = {
                "reuse_limit": k,
                "protocol": protocol,
                "split_seeds": list(SEEDS),
                "exposure": {},
                "models": {}
            }

            for field in (
                "any_code_seen",
                "accepted_seen",
                "wrong_answer_seen",
                "same_problem_seen",
                "same_component_seen",
                "same_specification_seen"
            ):

                row["exposure"][field] = describe([
                    r["observed_exposure"][field]
                    for r in selected
                ])

            for name in ("TFIDF", "Entity"):

                row["models"][name] = {}

                for field in (
                    "macro_f1",
                    "accuracy",
                    "roc_auc",
                    "tie_neutral_accuracy"
                ):

                    row["models"][name][field] = (
                        describe([
                            r["metrics"][name][field]
                            for r in selected
                        ])
                    )

            rho = row["exposure"][
                "any_code_seen"
            ]["mean"]

            f = row["models"][
                "TFIDF"
            ]["macro_f1"]

            e = row["models"][
                "Entity"
            ]["macro_f1"]

            print(
                f"{protocol:10s} "
                f"rho={rho:.4f} "
                f"TFIDF={f['mean']:.4f}"
                f"+/-{f['sample_sd']:.4f} "
                f"Entity={e['mean']:.4f}"
                f"+/-{e['sample_sd']:.4f}"
            )

            results.append(row)

    assert len(results) == 12

    base.save(
        root / "comparison.json",
        {
            "purpose":
                "repeated_natural_split_comparison",
            "split_seeds": list(SEEDS),
            "classifier_seed": 42,
            "partition_conditions": 60,
            "model_condition_evaluations": 120,
            "results": results,
            "individual_conditions": reports,
            "uncertainty":
                "descriptive_variation_across_splits",
            "test_evaluated": False
        }
    )

    print("[PASS] All 60 split conditions verified")
    print("[PASS] All 120 model evaluations reconciled")
    print("[PASS] Prediction and manifest hashes verified")
    print("[PASS] Five repetitions per split protocol")
    print("[PASS] Reserved test population untouched")
    print("Output:", root)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=("prepare", "worker", "compare"),
        required=True
    )

    p.add_argument(
        "--worker",
        type=int,
        choices=(0, 1)
    )

    p.add_argument(
        "--output",
        required=True,
        type=Path
    )

    a = p.parse_args()

    if a.stage == "prepare":

        prepare(a.output)

    elif a.stage == "worker":

        assert a.worker is not None

        worker(a.output, a.worker)

    else:

        compare(a.output)
