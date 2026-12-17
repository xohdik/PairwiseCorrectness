"""CPU-only view of study functions from vendor, with model imports omitted.
All function bodies are verbatim copies. See vendor/LICENSE.
"""
from pathlib import Path
import numpy as np
import math
from collections import Counter,defaultdict
import json
import os
import controlled_leakage_pilot as leakage

from types import SimpleNamespace
pilot = SimpleNamespace(load=leakage.load, rows=leakage.rows, sha=leakage.file_sha)
ARMS = Path(os.environ["PAIRWISE_AUDIT_ROOT"])/"controlled_leakage_pilot_20261205_200453"

def load_arm(k, rate):

    directory = ARMS / f"k{k}_exposure{rate}"

    report = pilot.load(
        directory / "summary.json"
    )

    manifest_path = (
        directory / "arm_manifest.json"
    )

    pred_path = (
        directory / "predictions.jsonl"
    )

    assert pilot.sha(manifest_path) == (
        report["arm_manifest_sha256"]
    )

    assert pilot.sha(pred_path) == (
        report["prediction_sha256"]
    )

    manifest = pilot.load(manifest_path)

    original_train, original_targets, donors = (
        leakage.load_regime(k)
    )

    expected_train, design = leakage.build_arm(
        original_train,
        original_targets,
        donors,
        rate
    )

    assert manifest["training_pair_ids"] == [
        r["pair_id"] for r in expected_train
    ]

    assert manifest["evaluation_pair_ids"] == [
        r["pair_id"] for r in original_targets
    ]

    assert manifest["donor_pair_ids"] == [
        r["pair_id"]
        for r in donors[:design["donor_pairs"]]
    ]

    assert len(expected_train) == 24895
    assert len(original_targets) == 1250

    assert not set(
        manifest["training_pair_ids"]
    ).intersection(
        manifest["evaluation_pair_ids"]
    )

    assert report["test_evaluated"] is False

    assert all(
        r["fold_roles"][0] != "test"
        for r in expected_train + original_targets
    )

    _, observed = leakage.exposure(
        expected_train, original_targets
    )

    assert observed == report["observed_exposure"]

    return (
        expected_train,
        original_targets,
        manifest,
        report
    )

def component_bootstrap(y, probabilities, components):

    _, indices = np.unique(
        components,
        return_inverse=True
    )

    n = len(np.unique(indices))

    rng = np.random.default_rng(2026)

    weights = rng.multinomial(
        n,
        np.full(n, 1.0/n),
        size=2000
    )

    results = {}

    for name, prob in probabilities.items():

        pred = np.asarray(prob) > 0.5

        def count(mask):

            return weights @ np.bincount(
                indices,
                weights=mask.astype(float),
                minlength=n
            )

        tp = count((y == 1) & pred)
        tn = count((y == 0) & ~pred)
        fp = count((y == 0) & pred)
        fn = count((y == 1) & ~pred)

        positive = (
            2 * tp
            / np.maximum(2*tp + fp + fn, 1)
        )

        negative = (
            2 * tn
            / np.maximum(2*tn + fp + fn, 1)
        )

        results[name] = (
            positive + negative
        ) / 2

    return results, n

ORIGINAL_LOAD_ARM = load_arm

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

