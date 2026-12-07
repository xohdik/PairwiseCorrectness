"""Matched shared- versus distinct-entity donor intervention."""
import os as _pairwise_os

import argparse
import math
import json
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
import torch

import train_pairwise_pilot as pilot
import controlled_leakage_pilot as leakage
import neural_leakage_pilot as neural
import graph_leakage_pilot as graph_run
import train_structural_pilot as graph


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

LEXICAL = AUDIT / "controlled_leakage_pilot_20261205_200453"

NEURAL = AUDIT / "neural_leakage_pilot_20261205_201823"

GRAPH = AUDIT / "graph_leakage_pilot_20261205_205553"

REUSE = (2, 3, 5)

MODELS = (
    "TFIDF", "Entity", "M1", "XTrue",
    "G-AST", "G-Seq"
)

ORIGINAL_LOAD_ARM = neural.load_arm


def accepted_side(r):

    assert r["label"] in (0, 1)

    side = "right" if r["label"] else "left"

    assert r[side + "_id"] == r["accepted_id"]

    return side


def wrong_side(r):

    side = (
        "left"
        if accepted_side(r) == "right"
        else "right"
    )

    assert r[side + "_id"] == r["wrong_answer_id"]

    return side


def accepted_hash(r):

    return r[accepted_side(r) + "_sha256"]


def wrong_hash(r):

    return r[wrong_side(r) + "_sha256"]


def accepted_tokens(r):

    return r[accepted_side(r) + "_tokens"]


def group(r):

    return r["problem_id"], r["language"]


def identity(r):

    return (
        r["pair_id"],
        r["problem_id"],
        r["component_id"],
        r["language"],
        r["label"]
    )


def candidate_inventory():

    path = leakage.DATASET / "pairs_k1.jsonl"

    summary = pilot.load(
        leakage.DATASET / "summary.json"
    )

    assert pilot.sha(path) == (
        summary["file_hashes"][path.name]
    )

    inventory = defaultdict(dict)

    for r in pilot.rows(path):

        if r["fold_roles"][0] != "validation":
            continue

        g = group(r)

        h = accepted_hash(r)

        assert h not in inventory[g]

        inventory[g][h] = r

    assert len(inventory) == 1250

    assert all(
        len(values) == 5
        for values in inventory.values()
    )

    return inventory


def construct(k, inventory):

    shared, targets, manifest, old_report = (
        ORIGINAL_LOAD_ARM(k, 100)
    )

    target_by_group = {
        group(r): r
        for r in targets
    }

    assert len(target_by_group) == 1250

    target_hashes = {
        h
        for r in targets
        for h in leakage.hashes(r)
    }

    donor_ids = set(
        manifest["donor_pair_ids"]
    )

    assert len(donor_ids) == 1250

    replacements = []
    distinct = []

    for r in shared:

        if r["pair_id"] not in donor_ids:

            distinct.append(r)
            continue

        target = target_by_group[group(r)]

        assert accepted_hash(r) == accepted_hash(target)

        assert wrong_hash(r) != wrong_hash(target)

        # The wrong-answer donor must not expose
        # any exact evaluation code entity.
        assert wrong_hash(r) not in target_hashes

        assert r["specification_sha256"] == (
            target["specification_sha256"]
        )

        candidates = [
            x
            for h, x in inventory[group(r)].items()
            if h not in target_hashes
            and h != wrong_hash(r)
        ]

        assert candidates, (
            "No eligible distinct donor",
            k, group(r)
        )

        # Deterministic closest-length matching.
        def rank(x):

            distance = abs(math.log(
                accepted_tokens(x)
                / accepted_tokens(r)
            ))

            return (
                distance,
                leakage.rank(accepted_hash(x))
            )

        alternative = min(
            candidates, key=rank
        )

        assert alternative["fold_roles"][0] == (
            "validation"
        )

        assert group(alternative) == group(r)

        assert alternative["component_id"] == (
            r["component_id"]
        )

        assert alternative["specification_sha256"] == (
            r["specification_sha256"]
        )

        a = accepted_side(r)
        b = accepted_side(alternative)

        # Construct a minimal, explicitly identified
        # counterfactual record. Do not carry over
        # obsolete pair-specific annotations.
        fields = (
            "problem_id",
            "component_id",
            "language",
            "label",
            "fold_roles",
            "specification_sha256",
            "slot",
            "reuse_limit",
            "accepted_id",
            "wrong_answer_id",
            "left_id",
            "right_id",
            "left_sha256",
            "right_sha256",
            "left_tokens",
            "right_tokens",
            "left_source",
            "right_source"
        )

        new = {
            f: r[f] for f in fields
        }

        for suffix in (
            "_id", "_sha256",
            "_tokens", "_source"
        ):

            new[a + suffix] = (
                alternative[b + suffix]
            )

        new["accepted_id"] = (
            alternative["accepted_id"]
        )

        new["pair_id"] = (
            "counterfactual:"
            + leakage.sha(json.dumps([
                k,
                r["pair_id"],
                accepted_hash(alternative)
            ]).encode())
        )

        new["counterfactual_donor"] = True

        new["original_donor_pair_id"] = (
            r["pair_id"]
        )

        assert wrong_hash(new) == wrong_hash(r)

        assert new["wrong_answer_id"] == (
            r["wrong_answer_id"]
        )

        assert new["label"] == r["label"]

        assert accepted_hash(new) not in (
            target_hashes
        )

        assert new["accepted_id"] != (
            target["accepted_id"]
        )

        assert new["specification_sha256"] == (
            r["specification_sha256"]
        )

        replacements.append({
            "original_pair_id": r["pair_id"],
            "counterfactual_pair_id":
                new["pair_id"],
            "alternative_source_pair_id":
                alternative["pair_id"],
            "problem_id": r["problem_id"],
            "language": r["language"],
            "shared_accepted_sha256":
                accepted_hash(r),
            "distinct_accepted_sha256":
                accepted_hash(new),
            "fixed_wrong_answer_sha256":
                wrong_hash(new),
            "shared_accepted_tokens":
                accepted_tokens(r),
            "distinct_accepted_tokens":
                accepted_tokens(new),
            "absolute_log_length_ratio":
                rank(alternative)[0]
        })

        distinct.append(new)

    assert len(replacements) == 1250

    assert len(shared) == len(distinct) == 24895

    assert Counter(
        leakage.stratum(r) for r in shared
    ) == Counter(
        leakage.stratum(r) for r in distinct
    )

    distinct_ids = {
        r["pair_id"] for r in distinct
    }

    assert len(distinct_ids) == 24895

    assert not distinct_ids.intersection(
        r["pair_id"] for r in targets
    )

    _, exposure_shared = leakage.exposure(
        shared, targets
    )

    _, exposure_distinct = leakage.exposure(
        distinct, targets
    )

    assert exposure_shared == (
        old_report["observed_exposure"]
    )

    assert exposure_shared["accepted_seen"] == 1

    assert exposure_distinct["any_code_seen"] == 0

    for field in (
        "same_problem_language_seen",
        "same_problem_seen",
        "same_component_seen",
        "same_specification_seen"
    ):

        assert exposure_shared[field] == (
            exposure_distinct[field]
        ) == 1.0

    assert {
        r["pair_id"]
        for r in shared
        if r["pair_id"] not in donor_ids
    } == {
        r["pair_id"]
        for r in distinct
        if not r.get("counterfactual_donor", False)
    }

    length_ratios = np.asarray([
        r["absolute_log_length_ratio"]
        for r in replacements
    ])

    new_manifest = {
        "training_pair_ids": [
            r["pair_id"] for r in distinct
        ],
        "evaluation_pair_ids": [
            r["pair_id"] for r in targets
        ],
        "donor_pair_ids": [
            r["counterfactual_pair_id"]
            for r in replacements
        ],
        "replacements": replacements
    }

    report = {
        "reuse_limit_of_background": k,
        "training_pairs": len(distinct),
        "evaluation_pairs": len(targets),
        "replaced_donors": len(replacements),
        "shared_arm_manifest_sha256":
            old_report["arm_manifest_sha256"],
        "observed_exposure": exposure_distinct,
        "shared_observed_exposure": exposure_shared,
        "absolute_log_length_ratio": {
            "median": float(
                np.median(length_ratios)
            ),
            "p90": float(
                np.quantile(length_ratios, 0.9)
            ),
            "maximum": float(
                length_ratios.max()
            )
        },
        "background_pairs_identical": True,
        "donor_wrong_answers_identical": True,
        "training_strata_preserved": True,
        "test_evaluated": False
    }

    return distinct, targets, new_manifest, report


def design_path(root, k):

    return root / "design" / f"k{k}"


def prepare(root):

    inventory = candidate_inventory()

    # Complete preflight for all regimes before
    # commencing expensive model training.

    plans = {
        k: construct(k, inventory)
        for k in REUSE
    }

    print(
        "[PASS] All matched donor designs feasible",
        flush=True
    )

    sources, roles = (
        leakage.load_source_inventory()
    )

    for k in REUSE:

        train, targets, manifest, report = plans[k]

        path = design_path(root, k)

        path.mkdir(
            parents=True,
            exist_ok=False
        )

        for r in train:

            expected = (
                "validation"
                if r.get("counterfactual_donor")
                else "train"
            )

            assert all(
                roles[h] == expected
                for h in leakage.hashes(r)
            )

        pilot.save(
            path / "arm_manifest.json",
            manifest
        )

        report["arm_manifest_sha256"] = (
            pilot.sha(path / "arm_manifest.json")
        )

        pilot.save(
            path / "summary.json",
            report
        )

        print(
            f"k={k}: "
            f"shared_code_seen="
            f"{report['shared_observed_exposure']['any_code_seen']:.4f}, "
            f"distinct_code_seen="
            f"{report['observed_exposure']['any_code_seen']:.4f}, "
            f"median_log_length_ratio="
            f"{report['absolute_log_length_ratio']['median']:.4f}",
            flush=True
        )

    for k in REUSE:

        train, targets, manifest, _ = plans[k]

        path = design_path(root, k)

        y = np.asarray([
            r["label"] for r in targets
        ])

        tfidf = leakage.train_tfidf(
            train, targets, sources
        )

        entity = leakage.entity_baseline(
            train, targets
        )

        pred_path = path / "predictions.jsonl"

        with pred_path.open(
            "w", encoding="utf-8"
        ) as f:

            for r, p, q in zip(
                targets, tfidf, entity
            ):

                record = {
                    key: r[key]
                    for key in (
                        "pair_id",
                        "problem_id",
                        "component_id",
                        "language",
                        "label"
                    )
                }

                record.update({
                    "tfidf_probability": float(p),
                    "entity_probability": float(q)
                })

                f.write(json.dumps(
                    record, sort_keys=True
                ) + "\n")

        report = pilot.load(
            path / "summary.json"
        )

        report["prediction_sha256"] = (
            pilot.sha(pred_path)
        )

        report["tfidf"] = leakage.metrics(
            y, tfidf
        )

        report["entity_baseline"] = leakage.metrics(
            y, entity
        )

        pilot.save(
            path / "summary.json",
            report
        )

        print(
            f"[PASS] k={k} "
            f"TFIDF={report['tfidf']['macro_f1']:.4f} "
            f"Entity={report['entity_baseline']['macro_f1']:.4f}",
            flush=True
        )

    print("[PASS] All six CPU conditions completed")


def install_matched_loader(root):

    inventory = candidate_inventory()

    plans = {
        k: construct(k, inventory)
        for k in REUSE
    }

    def loader(k, rate):

        assert k in REUSE
        assert rate == 100

        train, targets, manifest, expected = (
            plans[k]
        )

        path = design_path(root, k)

        report = pilot.load(
            path / "summary.json"
        )

        assert pilot.sha(
            path / "arm_manifest.json"
        ) == report["arm_manifest_sha256"]

        assert pilot.load(
            path / "arm_manifest.json"
        ) == manifest

        for field, value in expected.items():

            assert report[field] == value, field

        return train, targets, manifest, report

    neural.load_arm = loader

    return loader


def verify_model(path, root, name, k):

    summary = pilot.load(
        path / "summary.json"
    )

    design = pilot.load(
        design_path(root, k) / "summary.json"
    )

    assert summary["model"] == name

    assert summary["reuse_limit"] == k

    assert summary["fixed_epochs"] == 10

    assert summary["training_seed"] == 42

    assert summary["exposure_percentage"] == 100

    assert summary["training_pairs"] == 24895

    assert summary["evaluation_pairs"] == 1250

    assert summary["arm_manifest_sha256"] == (
        design["arm_manifest_sha256"]
    )

    assert summary["evaluation_used_for_selection"] is False

    assert summary["test_evaluated"] is False

    for filename, expected in summary[
        "file_hashes"
    ].items():

        assert pilot.sha(
            path / filename
        ) == expected

    return summary


def worker(root, name):

    install_matched_loader(root)

    assert torch.cuda.is_available()

    torch.backends.cuda.matmul.allow_tf32 = False

    device = torch.device("cuda:0")

    if name in ("M1", "XTrue"):

        x, c, lookup, roles = (
            neural.load_inventory(device)
        )

    else:

        store = graph.GraphStore(
            graph.GRAPH, device
        )

    for k in REUSE:

        path = root / name / f"k{k}_exposure100"

        if (path / "summary.json").exists():

            verify_model(
                path, root, name, k
            )

            print(
                "[PASS] Existing verified condition",
                path,
                flush=True
            )

            continue

        if name in ("M1", "XTrue"):

            neural.train_arm(
                root, name, k, 100,
                x, c, lookup, roles, device
            )

        else:

            graph_run.train_arm(
                root, name, k, 100,
                store, device
            )

        verify_model(
            path, root, name, k
        )

    print(
        "[PASS] All three conditions completed",
        name,
        flush=True
    )


def read_probabilities(path, field, targets):

    records = list(
        pilot.rows(path)
    )

    assert [
        identity(r) for r in records
    ] == [
        identity(r) for r in targets
    ]

    probabilities = np.asarray([
        r[field] for r in records
    ])

    assert np.isfinite(probabilities).all()

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)

    return probabilities


def existing_predictions(name, k, rate, targets):

    if name in ("TFIDF", "Entity"):

        path = (
            LEXICAL / f"k{k}_exposure{rate}"
        )

        report = pilot.load(
            path / "summary.json"
        )

        field = (
            "tfidf_probability"
            if name == "TFIDF"
            else "entity_probability"
        )

        pred = path / "predictions.jsonl"

        assert pilot.sha(pred) == (
            report["prediction_sha256"]
        )

    else:

        base = (
            NEURAL
            if name in ("M1", "XTrue")
            else GRAPH
        )

        path = (
            base / name
            / f"k{k}_exposure{rate}"
        )

        report = pilot.load(
            path / "summary.json"
        )

        assert report["fixed_epochs"] == 10

        assert report["training_seed"] == 42

        assert report[
            "evaluation_used_for_selection"
        ] is False

        field = "probability_right_accepted"

        pred = path / "predictions.jsonl"

        assert pilot.sha(pred) == (
            report["file_hashes"]["predictions.jsonl"]
        )

    assert report["test_evaluated"] is False

    return read_probabilities(
        pred, field, targets
    ), report


def distinct_predictions(root, name, k, targets):

    if name in ("TFIDF", "Entity"):

        path = design_path(root, k)

        report = pilot.load(
            path / "summary.json"
        )

        field = (
            "tfidf_probability"
            if name == "TFIDF"
            else "entity_probability"
        )

        pred = path / "predictions.jsonl"

        assert pilot.sha(pred) == (
            report["prediction_sha256"]
        )

    else:

        path = (
            root / name / f"k{k}_exposure100"
        )

        report = verify_model(
            path, root, name, k
        )

        pred = path / "predictions.jsonl"

        field = "probability_right_accepted"

    return read_probabilities(
        pred, field, targets
    ), report


def compare(root):

    loader = install_matched_loader(root)

    results = []

    for k in REUSE:

        _, targets, manifest, design = (
            loader(k, 100)
        )

        y = np.asarray([
            r["label"] for r in targets
        ])

        components = [
            r["component_id"] for r in targets
        ]

        probabilities = {}

        for name in MODELS:

            zero, zero_report = (
                existing_predictions(
                    name, k, 0, targets
                )
            )

            shared, shared_report = (
                existing_predictions(
                    name, k, 100, targets
                )
            )

            distinct, distinct_report = (
                distinct_predictions(
                    root, name, k, targets
                )
            )

            if name not in ("TFIDF", "Entity"):

                for field in (
                    "training_seed",
                    "fixed_epochs",
                    "batch_size",
                    "learning_rate",
                    "weight_decay",
                    "trainable_parameters",
                    "training_pairs",
                    "evaluation_pairs"
                ):

                    assert (
                        shared_report[field]
                        == distinct_report[field]
                        == zero_report[field]
                    ), (name, k, field)

                assert shared_report[
                    "arm_manifest_sha256"
                ] == design[
                    "shared_arm_manifest_sha256"
                ]

            probabilities[(name, "zero")] = zero

            probabilities[(name, "shared")] = shared

            probabilities[(name, "distinct")] = distinct

        metrics = {
            key: leakage.metrics(y, p)
            for key, p in probabilities.items()
        }

        samples, n_components = (
            neural.component_bootstrap(
                y, probabilities, components
            )
        )

        print(f"\n===== MATCHED DONORS: k={k} =====")

        for name in MODELS:

            a = metrics[(name, "zero")]

            b = metrics[(name, "shared")]

            c = metrics[(name, "distinct")]

            contrasts = {}

            for first, second in (
                ("shared", "distinct"),
                ("distinct", "zero"),
                ("shared", "zero")
            ):

                delta = (
                    metrics[(name, first)]["macro_f1"]
                    - metrics[(name, second)]["macro_f1"]
                )

                dist = (
                    samples[(name, first)]
                    - samples[(name, second)]
                )

                lo, hi = np.quantile(
                    dist, [0.025, 0.975]
                )

                contrasts[
                    first + "_minus_" + second
                ] = {
                    "macro_f1_difference":
                        float(delta),
                    "paired_95_percent_interval": [
                        float(lo), float(hi)
                    ]
                }

            effect = contrasts[
                "shared_minus_distinct"
            ]

            lo, hi = effect[
                "paired_95_percent_interval"
            ]

            print(
                f"{name:8s} "
                f"zero={a['macro_f1']:.4f} "
                f"distinct={c['macro_f1']:.4f} "
                f"shared={b['macro_f1']:.4f} "
                f"entity_delta="
                f"{effect['macro_f1_difference']:+.4f} "
                f"CI=[{lo:+.4f},{hi:+.4f}]"
            )

            results.append({
                "model": name,
                "reuse_limit": k,
                "evaluation_pairs": len(y),
                "evaluation_components": n_components,
                "zero": a,
                "shared": b,
                "distinct": c,
                "paired_contrasts": contrasts,
                "donor_design": design
            })

    assert len(results) == 18

    pilot.save(
        root / "comparison.json",
        {
            "purpose":
                "matched_donor_counterfactual_exposure",
            "new_conditions": 18,
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 2026,
            "bootstrap_unit": "connected_component",
            "training_seed": 42,
            "results": results,
            "test_evaluated": False
        }
    )

    print("[PASS] All 18 matched donor conditions verified")
    print("[PASS] Identical background training pairs")
    print("[PASS] Identical evaluation pairs")
    print("[PASS] Identical donor wrong-answer programs")
    print("[PASS] Identical problem/specification exposure")
    print("[PASS] Zero exact-code exposure in distinct arms")
    print("[PASS] Paired component-bootstrap contrasts")
    print("[PASS] No held-out test evaluation")
    print("Output:", root)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=("prepare", "train", "compare"),
        required=True
    )

    p.add_argument(
        "--model",
        choices=("M1", "XTrue", "G-AST", "G-Seq")
    )

    p.add_argument(
        "--output",
        type=Path,
        required=True
    )

    a = p.parse_args()

    if a.stage == "prepare":

        prepare(a.output)

    elif a.stage == "train":

        assert a.model

        worker(a.output, a.model)

    else:

        compare(a.output)
