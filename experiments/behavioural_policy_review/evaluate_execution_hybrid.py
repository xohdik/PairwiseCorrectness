"""Development validation of fixed execution-assisted prediction."""

import base64
import csv
import hashlib
import json
import sys

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

from score_reviewed_training import (
    digest,
    file_sha,
    load,
    rows,
    sample_rule
)


FULL, OUT = map(Path, sys.argv[1:])

AUDIT = FULL.parent

POLICY_DIR = Path(__file__).resolve().parent

N = 6250

BOOTSTRAPS = 2000

BOOTSTRAP_SEED = 2026


def save(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False
        ) + "\n"
    )


prep = load(FULL / "preparation.json")

summary = load(FULL / "execution_summary.json")

review = load(
    POLICY_DIR / "review_summary.json"
)

assert summary["verified_batches"] == 51

assert summary["verified_programs"] == 60355

assert not summary["test_evaluated"]

policy_path = POLICY_DIR / "policy_manifest.tsv"

assert file_sha(policy_path) == (
    review["manifest_sha256"]
)

assert review["manifest_sha256"] == (
    "66d0b5d3dd627223aec554de6e5af724f"
    "507865bc13e81a6cd2870f4069b93d3"
)

with policy_path.open(
    newline="", encoding="utf-8"
) as f:

    policies = {
        r["problem_id"]: r
        for r in csv.DictReader(
            f, delimiter="\t"
        )
    }

assert len(policies) == 1772

reference_path = (
    FULL / "private_reference/references.jsonl"
)

assert file_sha(reference_path) == (
    prep["reference_sha256"]
)

refs = list(rows(reference_path))

assert Counter(r["role"] for r in refs) == {
    "train": 24895,
    "validation": 6250
}

validation = sorted(
    (
        r for r in refs
        if r["role"] == "validation"
    ),
    key=lambda r: r["pair_id"]
)

assert len(validation) == N

pair_ids = [
    r["pair_id"] for r in validation
]

assert len(set(pair_ids)) == N

reference_by_id = {
    r["pair_id"]: r for r in validation
}

# Fixed method configuration before
# examining validation agreement.

configuration = {
    "primary": "restricted_hybrid",
    "sensitivity": "unrestricted_hybrid",
    "fallback": "existing_neural_score",
    "behavioural_override": "exactly_one_sample_match",
    "incomplete_execution": "abstain",
    "unsupported_policy": "abstain",
    "classification_threshold": 0.5,
    "hard_prediction_tie": "left",
    "bootstrap_unit": "component_id",
    "bootstrap_replicates": BOOTSTRAPS,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "policy_manifest_sha256":
        review["manifest_sha256"],
    "test_evaluated": False
}

save(
    OUT / "hybrid_configuration.json",
    configuration
)

print("===== LOAD VALIDATION SAMPLE INVENTORY =====")

inventory_path = (
    AUDIT
    / "execution_feasibility_20261205_233307"
    / "sample_inventory.json"
)

assert file_sha(inventory_path) == (
    prep["sample_inventory_sha256"]
)

samples = load(inventory_path)

inputs = {}
expecteds = {}

for ref in validation:

    if not ref["sample_available"]:
        continue

    problem = ref["problem_id"]

    if problem in inputs:
        continue

    p = policies[problem]

    s = samples[problem]

    inp = Path(
        s["input"]["path"]
    ).read_bytes()

    expected = (
        FULL / "private_reference"
        / ref["expected_file"]
    ).read_bytes()

    assert digest(inp) == (
        p["sample_input_sha256"]
    )

    assert digest(expected) == (
        p["sample_expected_sha256"]
    ) == ref["expected_sha256"]

    inputs[problem] = inp

    expecteds[problem] = expected

wanted = {
    p["program_id"]: (
        r["problem_id"], r["language"]
    )
    for r in validation
    for p in r["programs"]
    if p["execution_eligible"]
}

all_ids = {
    p["program_id"]
    for r in refs
    for p in r["programs"]
    if p["execution_eligible"]
}

assert len(all_ids) == 60355

print("===== READ EXISTING EXECUTION OBSERVATIONS =====")

seen = set()
scored = {}
all_status = Counter()

for item in prep["batch_inventory"]:

    b = (
        FULL / "batches"
        / f"batch_{item['batch']:03d}"
    )

    manifest = load(b / "batch.json")

    verified = load(b / "verification.json")

    path = b / "results.jsonl"

    assert file_sha(path) == (
        verified["results_sha256"]
    )

    assert verified["record_checksums_verified"]

    assert verified["bundle_sha256"] == (
        manifest["bundle_sha256"]
    ) == item["bundle_sha256"]

    local = set()

    for r in rows(path):

        claimed = r.pop("record_sha256")

        assert digest(
            json.dumps(
                r,
                sort_keys=True,
                separators=(",", ":")
            ).encode()
        ) == claimed

        if r["type"] != "result":
            continue

        pid = r["program_id"]

        assert pid in manifest["programs"]

        assert r["language"] == (
            manifest["programs"][pid]
        )

        assert pid not in seen

        seen.add(pid)
        local.add(pid)

        status = r["status"]

        all_status[status] += 1

        if pid not in wanted:
            continue

        problem, language = wanted[pid]

        assert language == r["language"]

        unrestricted = restricted = None

        if status == "executed":

            e = r["execution"]

            assert e["exit_code"] == 0

            assert e["termination"] == "completed"

            observed = base64.b64decode(
                e["stdout_base64"],
                validate=True
            )

            assert len(observed) <= 65536

            expected = expecteds[problem]

            unrestricted = (
                observed.split()
                == expected.split()
            )

            restricted = sample_rule(
                policies[problem]["comparison_policy"],
                observed,
                expected,
                inputs[problem]
            )

        scored[pid] = (
            status,
            unrestricted,
            restricted
        )

    assert local == set(manifest["programs"])

    if (item["batch"] + 1) % 10 == 0:

        print(
            f"Verified {item['batch'] + 1}/51 batches",
            flush=True
        )

assert seen == all_ids

assert set(scored) == set(wanted)

assert dict(all_status) == (
    summary["execution_statuses"]
)

print("[PASS] All execution identities verified")


def evidence_prediction(a, b):

    if a is None or b is None:
        return np.nan

    if a == b:
        return np.nan

    return float(b)


unrestricted_predictions = []
restricted_predictions = []

evidence_rows = []

# Predictions are constructed without
# consulting accepted/wrong-answer labels.

for ref in validation:

    side = {}

    for p in ref["programs"]:

        side[p["side"]] = (
            scored[p["program_id"]]
            if p["execution_eligible"]
            else (
                p["runtime_policy"],
                None,
                None
            )
        )

    a = side["left"]
    b = side["right"]

    u = evidence_prediction(a[1], b[1])
    r = evidence_prediction(a[2], b[2])

    unrestricted_predictions.append(u)
    restricted_predictions.append(r)

    evidence_rows.append({
        "pair_id": ref["pair_id"],
        "problem_id": ref["problem_id"],
        "component_id": ref["component_id"],
        "language": ref["language"],
        "left_status": a[0],
        "right_status": b[0],
        "left_unrestricted_match": a[1],
        "right_unrestricted_match": b[1],
        "left_restricted_match": a[2],
        "right_restricted_match": b[2],
        "unrestricted_prediction":
            None if np.isnan(u) else int(u),
        "restricted_prediction":
            None if np.isnan(r) else int(r)
    })

with (
    OUT / "validation_execution_predictions.jsonl"
).open("w") as f:

    for r in evidence_rows:

        f.write(json.dumps(r) + "\n")

U = np.asarray(
    unrestricted_predictions,
    dtype=np.float64
)

R = np.asarray(
    restricted_predictions,
    dtype=np.float64
)

# Ground-truth labels enter only evaluation.

Y = np.asarray(
    [r["label"] for r in validation],
    dtype=np.int64
)

assert set(Y.tolist()) == {0, 1}

LANG = np.asarray(
    [r["language"] for r in validation]
)

COMP = np.asarray(
    [r["component_id"] for r in validation]
)


def selective_metrics(y, predictions):

    mask = np.isfinite(predictions)

    covered = int(mask.sum())

    correct = int(
        (predictions[mask] == y[mask]).sum()
    )

    return {
        "pairs": len(y),
        "covered": covered,
        "agreements": correct,
        "contradictions": covered - correct,
        "abstentions": len(y) - covered,
        "coverage": covered / len(y),
        "conditional_agreement":
            correct / covered if covered else None,
        "correct_resolution":
            correct / len(y)
    }


execution_metrics = {
    "unrestricted": selective_metrics(Y, U),
    "restricted": selective_metrics(Y, R)
}

execution_by_language = {}

for language in sorted(set(LANG)):

    mask = LANG == language

    execution_by_language[language] = {
        "unrestricted":
            selective_metrics(Y[mask], U[mask]),
        "restricted":
            selective_metrics(Y[mask], R[mask])
    }

save(
    OUT / "validation_execution_summary.json",
    {
        "overall": execution_metrics,
        "by_language": execution_by_language,
        "sample_policy_is_proxy": True,
        "official_judge_verified": False,
        "test_evaluated": False
    }
)

print("\n===== VALIDATION EXECUTION RESULTS =====")

print(
    json.dumps(
        execution_metrics, indent=2
    )
)


def hard_predictions(p):
    return (p > 0.5).astype(np.int64)


def neutral_correct(y, p):

    return np.where(
        p == 0.5,
        0.5,
        hard_predictions(p) == y
    ).astype(np.float64)


def metrics(y, p):

    assert len(y) == len(p)

    assert np.isfinite(p).all()

    assert ((p >= 0) & (p <= 1)).all()

    hard = hard_predictions(p)

    return {
        "pairs": len(y),
        "accuracy": float(
            accuracy_score(y, hard)
        ),
        "tie_neutral_accuracy": float(
            neutral_correct(y, p).mean()
        ),
        "macro_f1": float(
            f1_score(
                y, hard,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc": (
            float(roc_auc_score(y, p))
            if len(np.unique(y)) == 2
            else None
        ),
        "ties": int((p == 0.5).sum())
    }


components, inverse = np.unique(
    COMP,
    return_inverse=True
)

component_count = len(components)

component_sizes = np.bincount(inverse)


def paired_bootstrap(base, hybrid):

    a = neutral_correct(Y, base)
    b = neutral_correct(Y, hybrid)

    changes = np.bincount(
        inverse,
        weights=b-a,
        minlength=component_count
    )

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    values = []

    for _ in range(BOOTSTRAPS):

        selected = rng.integers(
            0,
            component_count,
            size=component_count
        )

        delta = (
            changes[selected].sum()
            / component_sizes[selected].sum()
        )

        values.append(float(delta))

    low, high = np.quantile(
        values, [0.025, 0.975]
    )

    return {
        "delta_tie_neutral_accuracy":
            float((b-a).mean()),
        "ci95": [float(low), float(high)],
        "components": component_count,
        "replicates": BOOTSTRAPS,
        "conditional_on_existing_model": True
    }


# Reuse only designated fold-0 development
# prediction artifacts. Do not load test outputs.

pilot_roots = [
    AUDIT / "neural_comparison_pilot_20261204_165132",
    AUDIT / "cross_attention_pilot_20261205_131151",
    AUDIT / "codet5p_control_20261205_142450",
    AUDIT / "structural_training_pilot_20261205_194037"
]

ID_KEYS = (
    "pair_id",
    "pairid",
    "id"
)

LABEL_KEYS = (
    "label",
    "y",
    "y_true",
    "target",
    "gold",
    "true_label"
)

PROB_KEYS = (
    "probability_right_accepted",
    "probability",
    "prob",
    "prob_right",
    "p_right",
    "prob_1",
    "p1",
    "p",
    "pred_prob",
    "y_prob",
    "prediction_probability"
)


def field(row, names):

    for name in names:

        if name in row:
            return name

    raise KeyError(
        "No supported field among " + str(names)
    )


def load_baseline(path):

    records = list(rows(path))

    if len(records) != N:

        raise ValueError(
            f"Expected {N} rows; found {len(records)}"
        )

    first = records[0]

    id_key = field(first, ID_KEYS)

    label_key = field(first, LABEL_KEYS)

    prob_key = field(first, PROB_KEYS)

    result = {}

    for row in records:

        pid = row[id_key]

        if pid not in reference_by_id:

            raise ValueError(
                "Pair identity does not match validation"
            )

        if pid in result:

            raise ValueError("Duplicate pair identity")

        ref = reference_by_id[pid]

        if int(row[label_key]) != ref["label"]:

            raise ValueError("Label mismatch")

        for key in (
            "problem_id",
            "component_id",
            "language"
        ):

            if key in row and row[key] != ref[key]:

                raise ValueError(
                    f"Identity mismatch: {key}"
                )

        if "role" in row and row["role"] not in (
            "val", "validation"
        ):

            raise ValueError("Unexpected partition")

        value = float(row[prob_key])

        if not np.isfinite(value):

            raise ValueError("Nonfinite probability")

        if not 0 <= value <= 1:

            raise ValueError(
                "Not a class-1 probability"
            )

        if prob_key != "probability_right_accepted":
            raise ValueError("Unverified probability orientation")

        if "prediction" not in row:
            raise ValueError("Missing saved hard prediction")

        if int(row["prediction"]) != int(value > 0.5):
            raise ValueError("Saved prediction and probability disagree")

        if row.get("role") != "validation":
            raise ValueError("Expected validation partition")

        result[pid] = value

    assert set(result) == set(pair_ids)

    return (
        np.asarray(
            [result[pid] for pid in pair_ids],
            dtype=np.float64
        ),
        {
            "pair_id_key": id_key,
            "label_key": label_key,
            "probability_key": prob_key
        }
    )


print("\n===== DISCOVER ALIGNED NEURAL PREDICTIONS =====")

baseline_results = []

skipped = []

prediction_dir = OUT / "hybrid_predictions"

prediction_dir.mkdir()

for root in pilot_roots:

    if not root.is_dir():
        continue

    for path in sorted(
        root.rglob("*pred*.jsonl")
    ):

        relative = path.relative_to(root)

        if "test" in str(relative).lower():
            continue

        # Exclude permuted-input diagnostics.
        if "perm" in str(relative).lower():
            continue

        try:

            base, schema = load_baseline(path)

        except (
            ValueError,
            KeyError,
            TypeError,
            AssertionError
        ) as exc:

            try:

                first = next(rows(path))

                keys = sorted(first)

            except Exception:

                keys = []

            skipped.append({
                "path": str(path),
                "reason": str(exc),
                "available_fields": keys
            })

            continue

        name = root.name + "/" + str(relative)

        HU = np.where(
            np.isfinite(U), U, base
        )

        HR = np.where(
            np.isfinite(R), R, base
        )

        result = {
            "model": name,
            "source": str(path),
            "source_sha256": file_sha(path),
            "schema": schema,
            "neural": metrics(Y, base),
            "unrestricted_hybrid": metrics(Y, HU),
            "restricted_hybrid": metrics(Y, HR),
            "unrestricted_hybrid_contrast":
                paired_bootstrap(base, HU),
            "restricted_hybrid_contrast":
                paired_bootstrap(base, HR),
            "by_language": {}
        }

        restricted_mask = np.isfinite(R)

        result["neural_on_covered_pairs"] = (
            metrics(
                Y[restricted_mask],
                base[restricted_mask]
            )
            if restricted_mask.any()
            else None
        )

        result["neural_on_fallback_pairs"] = (
            metrics(
                Y[~restricted_mask],
                base[~restricted_mask]
            )
            if (~restricted_mask).any()
            else None
        )

        for language in sorted(set(LANG)):

            mask = LANG == language

            result["by_language"][language] = {
                "neural":
                    metrics(Y[mask], base[mask]),
                "unrestricted_hybrid":
                    metrics(Y[mask], HU[mask]),
                "restricted_hybrid":
                    metrics(Y[mask], HR[mask])
            }

        baseline_results.append(result)

        identifier = digest(
            name.encode()
        )[:16]

        prediction_path = (
            prediction_dir
            / f"{identifier}.jsonl"
        )

        with prediction_path.open("w") as f:

            for i, pid in enumerate(pair_ids):

                f.write(json.dumps({
                    "pair_id": pid,
                    "component_id": str(COMP[i]),
                    "language": str(LANG[i]),
                    "label": int(Y[i]),
                    "neural_probability": float(base[i]),
                    "unrestricted_hybrid_score":
                        float(HU[i]),
                    "restricted_hybrid_score":
                        float(HR[i]),
                    "restricted_override":
                        bool(restricted_mask[i])
                }) + "\n")

        contrast = result[
            "restricted_hybrid_contrast"
        ]

        print("\nMODEL:", name)

        print(
            "Neural macro-F1:",
            round(result["neural"]["macro_f1"], 6)
        )

        print(
            "Unrestricted hybrid macro-F1:",
            round(
                result[
                    "unrestricted_hybrid"
                ]["macro_f1"],
                6
            )
        )

        print(
            "Restricted hybrid macro-F1:",
            round(
                result[
                    "restricted_hybrid"
                ]["macro_f1"],
                6
            )
        )

        print(
            "Restricted delta accuracy:",
            round(
                contrast[
                    "delta_tie_neutral_accuracy"
                ],
                6
            )
        )

        print("Paired 95% CI:", contrast["ci95"])

save(
    OUT / "skipped_prediction_files.json",
    skipped
)

report = {
    "validation_pairs": N,
    "component_count": component_count,
    "execution": execution_metrics,
    "execution_by_language": execution_by_language,
    "aligned_baseline_count": len(baseline_results),
    "baseline_comparisons": baseline_results,
    "skipped_prediction_files": len(skipped),
    "validation_scored": True,
    "test_evaluated": False,
    "new_training_runs": 0,
    "new_program_executions": 0,
    "official_judge_verified": False,
    "development_evaluation_only": True
}

save(OUT / "summary.json", report)

print("\n===== HYBRID COMPARISON SUMMARY =====")

print(
    f"{'Model':45s} "
    f"{'Neural F1':>10s} "
    f"{'Hybrid-U':>10s} "
    f"{'Hybrid-R':>10s}"
)

for r in baseline_results:

    model = r["model"][-45:]

    print(
        f"{model:45s} "
        f"{r['neural']['macro_f1']:10.4f} "
        f"{r['unrestricted_hybrid']['macro_f1']:10.4f} "
        f"{r['restricted_hybrid']['macro_f1']:10.4f}"
    )

print("\nAligned baseline files:", len(baseline_results))

print("Skipped prediction files:", len(skipped))

print("[PASS] All 6250 validation pairs scored")

print("[PASS] No new model training")

print("[PASS] No new program execution")

print("[PASS] No held-out test evaluation")

if baseline_results:

    print("[PASS] Hybrid development comparisons completed")

else:

    print(
        "[REVIEW] No compatible saved neural "
        "prediction schema found"
    )

    print(
        "Inspect:",
        OUT / "skipped_prediction_files.json"
    )

print("Output:", OUT)

