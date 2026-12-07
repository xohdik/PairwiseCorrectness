import os
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

P = Path(os.environ["PROTOCOL"])
O = Path(os.environ["PRED"])
R = Path(os.environ["RESULTS"])
H = P / "heldout"

SEEDS = (42, 123, 456)
LANGUAGES = (
    "c", "cpp", "java",
    "javascript", "python", "ruby"
)

def load(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open() as f:
        return [
            json.loads(line)
            for line in f if line.strip()
        ]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(8388608), b""
        ):
            h.update(block)
    return h.hexdigest()

def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(
        obj, indent=2,
        sort_keys=True,
        allow_nan=False
    ) + "\n")
    tmp.replace(path)

def write_csv(path, records):
    assert records
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)

assert not (R / "summary.json").exists(), (
    "Completed analysis already exists"
)

protocol = load(P / "protocol.json")
stats = protocol["statistics"]
lock_path = P / "effective_checkpoint_lock.json"
lock = load(lock_path)

assert protocol["status"] == "frozen"
assert protocol["primary_metric"] == "macro_f1"
assert stats["bootstrap_replicates"] == 10000
assert stats["bootstrap_seed"] == 2026
assert stats["bootstrap_unit"] == "connected_component"
assert stats["primary_interval_level"] == 0.99
assert protocol["training_seeds"] == list(SEEDS)

assert sha(lock_path) == (
    "e4e96d9749ef31c0a32fbe4c1cabfef55"
    "a13545d3b49943f4d2f109039166616"
)

assert len(lock["checkpoints"]) == 30

verification = load(H / "input_verification.json")

for name, expected in verification["file_hashes"].items():
    assert sha(H / name) == expected, name

pairs = rows(H / "inference_inputs.jsonl")

assert len(pairs) == 7905
assert len({r["pair_id"] for r in pairs}) == 7905

pair_lookup = {
    r["pair_id"]: i
    for i, r in enumerate(pairs)
}

languages = np.asarray([
    r["language"] for r in pairs
])

components = np.asarray([
    r["component_id"] for r in pairs
])

assert len(set(components)) == 400

print("===== LOCK PREDICTIONS BEFORE LABEL ACCESS =====")

inventory = {}
predictions = {}
expected_sets = {}

for model in (
    "M1", "Random-M1",
    "G-AST", "G-Rewire", "G-Seq",
    "CodeRanker-Binary", "XTrue", "XPerm"
):
    for seed in SEEDS:
        expected_sets[f"{model}_seed_{seed}"] = (
            model, seed, None, False
        )

for model in ("XTrue", "XPerm"):
    for seed in SEEDS:
        expected_sets[
            f"{model}_seed_{seed}_permuted"
        ] = (model, seed, None, True)

for language in ("python", "java"):
    for seed in SEEDS:
        expected_sets[
            f"Scratch-GAT_{language}_seed_{seed}"
        ] = ("Scratch-GAT", seed, language, False)

expected_sets["TF-IDF"] = (
    "TF-IDF", None, None, False
)

assert len(expected_sets) == 37

actual_sets = {
    p.parent.name
    for p in O.glob("*/summary.json")
}

assert actual_sets == set(expected_sets)

for name, definition in sorted(expected_sets.items()):

    model, seed, language, permuted = definition

    directory = O / name
    summary_path = directory / "summary.json"
    path = directory / "predictions.jsonl"

    s = load(summary_path)

    assert s["model"] == model
    assert s["seed"] == seed
    assert s["labels_loaded"] is False
    assert s["test_metrics_computed"] is False
    assert s["checkpoint_lock_sha256"] == sha(lock_path)
    assert sha(path) == s["predictions_sha256"]

    if model != "TF-IDF":

        matches = [
            r for r in lock["checkpoints"]
            if r["model"] == model
            and r["seed"] == seed
            and r["checkpoint_sha256"]
                == s["checkpoint_sha256"]
        ]

        assert len(matches) == 1

    else:

        assert s["validation_replay_max_error"] <= 1e-5

    expected = (
        pairs if language is None
        else [
            r for r in pairs
            if r["language"] == language
        ]
    )

    data = rows(path)

    assert len(data) == len(expected) == s["pairs"]

    assert [r["pair_id"] for r in data] == [
        r["pair_id"] for r in expected
    ]

    probability = np.asarray([
        r["probability_right_accepted"]
        for r in data
    ], dtype=np.float64)

    hard = np.asarray([
        r["prediction"] for r in data
    ], dtype=np.int64)

    assert np.isfinite(probability).all()
    assert ((probability >= 0) &
            (probability <= 1)).all()

    assert np.array_equal(
        hard, (probability > 0.5).astype(int)
    )

    for row, reference in zip(data, expected):

        for field in (
            "pair_id", "component_id",
            "problem_id", "language"
        ):
            assert row[field] == reference[field]

        if model in ("XTrue", "XPerm"):
            assert row["specification_condition"] == (
                "permuted" if permuted else "correct"
            )

    indices = np.asarray([
        pair_lookup[r["pair_id"]]
        for r in data
    ])

    predictions[name] = (
        indices, probability, hard
    )

    inventory[name] = {
        "pairs": len(data),
        "predictions_sha256": sha(path),
        "summary_sha256": sha(summary_path),
        "checkpoint_sha256":
            s.get("checkpoint_sha256")
    }

    print("[PASS]", name, len(data))

assert sum(
    r["pairs"] for r in inventory.values()
) == 253395

seal = {
    "prediction_sets": 37,
    "total_predictions": 253395,
    "protocol_sha256": sha(P / "protocol.json"),
    "effective_checkpoint_lock_sha256": sha(lock_path),
    "protocol_amendment_sha256": sha(
        P / "protocol_amendment.json"
    ),
    "analysis_script_sha256": sha(Path(__file__)),
    "files": inventory
}

save(R / "prediction_lock.json", seal)

print("[PASS] All predictions sealed before label access")

print("===== OPEN VERIFIED HELD-OUT LABELS =====")

gold_path = H / "test_pairs.jsonl"
manifest = load(H / "manifest.json")

assert sha(gold_path) == manifest[
    "test_manifest_sha256"
], "Gold manifest hash mismatch"

gold = rows(gold_path)

assert len(gold) == 7905

reference = {
    r["pair_id"]: r
    for r in gold
}

assert len(reference) == 7905
assert set(reference) == set(pair_lookup)

for pair in pairs:

    r = reference[pair["pair_id"]]

    for field in (
        "pair_id", "component_id",
        "problem_id", "language"
    ):
        assert pair[field] == r[field]

    assert r["label"] in (0, 1)

Y = np.asarray([
    reference[r["pair_id"]]["label"]
    for r in pairs
], dtype=np.int64)

assert set(Y) == {0, 1}

save(R / "evaluation_access.json", {
    "prediction_lock_sha256": sha(
        R / "prediction_lock.json"
    ),
    "gold_sha256": sha(gold_path),
    "test_labels_loaded": True,
    "test_based_selection": False,
    "training_performed": False
})

print("[PASS] Gold labels aligned by pair identifier")
print("Label distribution:", dict(Counter(Y.tolist())))

def metrics(y, p, hard):

    return {
        "pairs": len(y),
        "macro_f1": float(f1_score(
            y, hard,
            labels=[0, 1],
            average="macro",
            zero_division=0
        )),
        "accuracy": float(
            accuracy_score(y, hard)
        ),
        "roc_auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2 else None
        ),
        "tie_neutral_accuracy": float(
            np.where(
                p == 0.5, 0.5, hard == y
            ).mean()
        ),
        "ties": int((p == 0.5).sum()),
        "predicted_right_fraction": float(
            hard.mean()
        )
    }

def group_name(name):

    model, seed, language, permuted = (
        expected_sets[name]
    )

    if model in ("XTrue", "XPerm"):
        return model + (
            "_permuted" if permuted else "_correct"
        )

    if model == "Scratch-GAT":
        return model + "_" + language

    return model

print("===== COMPUTE PER-SEED METRICS =====")

per_seed = []
per_language = []
groups = defaultdict(list)
groups_by_language = defaultdict(list)

for name, (ix, p, hard) in predictions.items():

    group = group_name(name)

    seed = expected_sets[name][1]

    result = metrics(Y[ix], p, hard)

    per_seed.append({
        "prediction_set": name,
        "model": group,
        "seed": seed,
        **result
    })

    groups[group].append(result)

    for language in LANGUAGES:

        mask = languages[ix] == language

        if not mask.any():
            continue

        result_language = metrics(
            Y[ix][mask], p[mask], hard[mask]
        )

        per_language.append({
            "prediction_set": name,
            "model": group,
            "seed": seed,
            "language": language,
            **result_language
        })

        groups_by_language[
            (group, language)
        ].append(result_language)

METRICS = (
    "macro_f1",
    "accuracy",
    "roc_auc",
    "tie_neutral_accuracy"
)

def aggregate(items):

    report = {
        "runs": len(items),
        "pairs_per_run": items[0]["pairs"]
    }

    assert len({
        item["pairs"] for item in items
    }) == 1

    for field in METRICS:

        values = [
            r[field] for r in items
            if r[field] is not None
        ]

        report[field + "_mean"] = (
            float(np.mean(values))
            if values else None
        )

        report[field + "_sd"] = (
            float(np.std(values, ddof=1))
            if len(values) > 1 else None
        )

    return report

aggregated = {
    name: aggregate(items)
    for name, items in groups.items()
}

language_aggregated = [
    {
        "model": group,
        "language": language,
        **aggregate(items)
    }
    for (group, language), items
    in sorted(groups_by_language.items())
]

write_csv(R / "per_seed_metrics.csv", per_seed)
write_csv(R / "per_language_metrics.csv", per_language)

write_csv(R / "model_summary.csv", [
    {"model": name, **values}
    for name, values in sorted(aggregated.items())
])

write_csv(
    R / "language_summary.csv",
    language_aggregated
)

print("\n===== HELD-OUT MODEL PERFORMANCE =====")

for name, result in sorted(aggregated.items()):

    sd = result["macro_f1_sd"]

    print(
        f"{name:26s} "
        f"F1={result['macro_f1_mean']:.6f} "
        f"SD={sd:.6f}" if sd is not None else
        f"{name:26s} "
        f"F1={result['macro_f1_mean']:.6f} "
        "SD=N/A"
    )

print("===== COMPONENT-LEVEL BOOTSTRAP =====")

component_ids, inverse = np.unique(
    components,
    return_inverse=True
)

K = len(component_ids)

assert K == 400

B = stats["bootstrap_replicates"]

rng = np.random.default_rng(
    stats["bootstrap_seed"]
)

# All contrasts and seeds share the same
# connected-component resamples.

weights = rng.multinomial(
    K,
    np.full(K, 1.0 / K),
    size=B
).astype(np.float64)

assert weights.shape == (10000, 400)
assert np.all(weights.sum(axis=1) == K)

def macro_f1_from_counts(matrix):

    tn, fp, fn, tp = matrix.T

    denominator0 = 2 * tn + fp + fn
    denominator1 = 2 * tp + fp + fn

    f0 = np.divide(
        2 * tn, denominator0,
        out=np.zeros_like(tn, dtype=float),
        where=denominator0 != 0
    )

    f1 = np.divide(
        2 * tp, denominator1,
        out=np.zeros_like(tp, dtype=float),
        where=denominator1 != 0
    )

    return (f0 + f1) / 2

primary_groups = {
    "M1", "TF-IDF", "Random-M1",
    "XTrue_correct", "XTrue_permuted",
    "XPerm_correct", "XPerm_permuted",
    "G-AST", "G-Rewire", "G-Seq"
}

bootstrap_groups = defaultdict(list)

for name, (ix, p, hard) in predictions.items():

    group = group_name(name)

    if group not in primary_groups:
        continue

    assert np.array_equal(
        ix, np.arange(len(Y))
    )

    codes = 2 * Y + hard

    counts = np.bincount(
        inverse * 4 + codes,
        minlength=K * 4
    ).reshape(K, 4)

    assert counts.sum() == 7905

    actual = macro_f1_from_counts(
        counts.sum(axis=0).reshape(1, 4)
    )[0]

    assert abs(
        actual - f1_score(
            Y, hard,
            labels=[0, 1],
            average="macro",
            zero_division=0
        )
    ) <= 1e-12

    sample = macro_f1_from_counts(
        weights @ counts
    )

    assert len(sample) == B
    assert np.isfinite(sample).all()

    bootstrap_groups[group].append(sample)

    print("[PASS] Bootstrap:", name)

bootstrap_means = {}

for name in primary_groups:

    samples = bootstrap_groups[name]

    assert len(samples) == (
        1 if name == "TF-IDF" else 3
    )

    bootstrap_means[name] = np.mean(
        samples, axis=0
    )

contrasts = [
    (
        "M1 minus TF-IDF",
        {"M1": 1, "TF-IDF": -1}
    ),
    (
        "M1 minus Random-M1",
        {"M1": 1, "Random-M1": -1}
    ),
    (
        "Specification correspondence interaction",
        {
            "XTrue_correct": 1,
            "XTrue_permuted": -1,
            "XPerm_correct": -1,
            "XPerm_permuted": 1
        }
    ),
    (
        "G-AST minus G-Rewire",
        {"G-AST": 1, "G-Rewire": -1}
    ),
    (
        "G-AST minus G-Seq",
        {"G-AST": 1, "G-Seq": -1}
    )
]

assert [name for name, _ in contrasts] == (
    protocol["primary_contrasts"]
)

contrast_results = []
replicates = {}

print("\n===== FIVE PRIMARY CONFIRMATORY CONTRASTS =====")

for i, (name, terms) in enumerate(contrasts, 1):

    effect = sum(
        sign * aggregated[model]["macro_f1_mean"]
        for model, sign in terms.items()
    )

    sample = sum(
        sign * bootstrap_means[model]
        for model, sign in terms.items()
    )

    low, high = np.quantile(
        sample, [0.005, 0.995]
    )

    result = {
        "contrast": name,
        "macro_f1_difference": float(effect),
        "ci99_lower": float(low),
        "ci99_upper": float(high),
        "excludes_zero": bool(low > 0 or high < 0),
        "direction": (
            "positive" if low > 0 else
            "negative" if high < 0 else
            "inconclusive"
        ),
        "bootstrap_replicates": B,
        "components": K,
        "multiplicity": "Bonferroni_5"
    }

    contrast_results.append(result)
    replicates[f"contrast_{i}"] = sample

    print(
        f"C{i}: {name}\n"
        f"    Delta={effect:+.6f}\n"
        f"    99% CI=[{low:+.6f}, {high:+.6f}]\n"
        f"    Interpretation={result['direction']}"
    )

write_csv(
    R / "primary_contrasts.csv",
    contrast_results
)

np.savez_compressed(
    R / "bootstrap_replicates.npz",
    **replicates
)

np.save(
    R / "component_bootstrap_weights.npy",
    weights.astype(np.int16)
)

print("\n===== PRESERVE FINAL ANALYSIS =====")

report = {
    "status": "confirmatory_analysis_completed",
    "test_pairs": len(Y),
    "test_components": K,
    "prediction_sets": 37,
    "total_predictions": 253395,
    "locked_neural_checkpoints": 30,
    "primary_metric": "macro_f1",
    "statistics": stats,
    "protocol_sha256": sha(P / "protocol.json"),
    "checkpoint_lock_sha256": sha(lock_path),
    "prediction_lock_sha256": sha(
        R / "prediction_lock.json"
    ),
    "gold_sha256": sha(gold_path),
    "model_results": aggregated,
    "primary_contrasts": contrast_results,
    "per_language_results": language_aggregated,
    "test_evaluated": True,
    "test_based_model_selection": False,
    "test_based_threshold_tuning": False,
    "test_based_sample_exclusion": False,
    "additional_training": False,
    "interval_interpretation":
        "Conditional on fitted checkpoints"
}

save(R / "summary.json", report)

print("[PASS] All five primary contrasts evaluated")
print("[PASS] 10,000 shared component bootstrap replicates")
print("[PASS] All seeds retained")
print("[PASS] No test-based selection or threshold tuning")
print("[PASS] No additional model training")
print("Results:", R)

print("===== PHASE 16 CORE ANALYSIS COMPLETED =====")
