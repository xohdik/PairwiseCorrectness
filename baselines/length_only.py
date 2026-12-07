"""Directional length-only development baseline."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def feature(left, right):
    return math.log1p(right) - math.log1p(left)


def self_test():

    assert feature(100, 500) == -feature(500, 100)
    assert feature(100, 100) == 0

    print("[PASS] Directional feature tests")


def run(dataset, output):

    s = json.loads(
        (dataset / "summary.json").read_text()
    )

    assert s["development_pilot_allowed"]
    assert s["pairs_per_regime"] == 39050

    path = dataset / "pairs_k1.jsonl"

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert digest == s["file_hashes"][path.name]

    assert digest == (
        "6aca6c6b9d6d0cc014b030148ab26c6da"
        "988b32eeb8fa5152a78b1e467ba5ada"
    )

    data = {
        "train": [],
        "validation": []
    }

    skipped_test = 0

    with path.open() as f:

        for line in f:

            r = json.loads(line)
            role = r["fold_roles"][0]

            if role == "test":
                skipped_test += 1
                continue

            assert role in data

            data[role].append((
                feature(
                    r["left_tokens"],
                    r["right_tokens"]
                ),
                r["label"],
                r["language"]
            ))

    assert skipped_test == 7905
    assert len(data["train"]) == 24895
    assert len(data["validation"]) == 6250

    arrays = {}

    for role, values in data.items():

        x, y, lang = zip(*values)

        arrays[role] = (
            np.asarray(x).reshape(-1, 1),
            np.asarray(y),
            np.asarray(lang)
        )

    xt, yt, _ = arrays["train"]
    xv, yv, languages = arrays["validation"]

    model = LogisticRegression(
        C=1.0,
        fit_intercept=False,
        solver="lbfgs",
        max_iter=1000,
        random_state=42
    )

    model.fit(xt, yt)

    prob = model.predict_proba(xv)[:, 1]
    swapped = model.predict_proba(-xv)[:, 1]

    assert np.allclose(
        prob + swapped, 1.0,
        atol=1e-12
    )

    pred = (prob > 0.5).astype(int)

    majority = int(np.bincount(yt).argmax())
    majority_pred = np.full_like(yv, majority)

    per_language = {}

    for lang in sorted(set(languages)):

        mask = languages == lang

        per_language[lang] = {
            "pairs": int(mask.sum()),
            "accuracy": float(
                accuracy_score(
                    yv[mask], pred[mask]
                )
            ),
            "macro_f1": float(
                f1_score(
                    yv[mask],
                    pred[mask],
                    labels=[0, 1],
                    average="macro",
                    zero_division=0
                )
            ),
            "ties": int(
                np.sum(prob[mask] == 0.5)
            )
        }

    report = {
        "baseline": "directional_length_only",
        "purpose": "development_pilot",
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": digest,
        "fold": 0,
        "reuse_limit": 1,
        "seed": 42,
        "training_pairs": len(yt),
        "validation_pairs": len(yv),
        "test_pairs_not_evaluated": skipped_test,
        "coefficient": float(model.coef_[0, 0]),
        "validation_accuracy": float(
            accuracy_score(yv, pred)
        ),
        "validation_macro_f1": float(
            f1_score(
                yv, pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),
        "majority_accuracy": float(
            accuracy_score(yv, majority_pred)
        ),
        "majority_macro_f1": float(
            f1_score(
                yv, majority_pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),
        "validation_ties": int(
            np.sum(prob == 0.5)
        ),
        "tie_policy": "predict_label_0",
        "per_language": per_language,
        "swap_probability_check": True,
        "test_evaluated": False
    }

    output.mkdir(parents=True, exist_ok=False)

    (output / "summary.json").write_text(
        json.dumps(
            report, indent=2, sort_keys=True
        ) + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] Dataset checksum verified")
    print("[PASS] Training-only model fitting")
    print("[PASS] Swap probability consistency")
    print("[PASS] Six-language validation results")
    print("[PASS] Held-out test predictions not generated")


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--dataset", type=Path, required=True
    )

    p.add_argument(
        "--output", type=Path, required=True
    )

    a = p.parse_args()

    self_test()
    run(a.dataset, a.output)
