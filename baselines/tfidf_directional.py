"""Independent directional TF-IDF development baseline."""

import argparse
import hashlib
import json
import time
import warnings
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import sklearn

from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def vectorizer(min_df=3):

    return TfidfVectorizer(
        token_pattern=r"(?u)\w+|[^\w\s]",
        lowercase=False,
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=100000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32
    )


def classifier():

    return LogisticRegression(
        C=1.0,
        fit_intercept=False,
        solver="liblinear",
        max_iter=1000,
        random_state=42
    )


def self_test():

    docs = [
        "int a=1;",
        "int a=2;",
        "return a;",
        "return b;"
    ]

    v = vectorizer(min_df=1)

    x = v.fit_transform(docs)

    delta = (
        x[[1, 0, 3, 2]]
        - x[[0, 1, 2, 3]]
    )

    model = classifier()
    model.fit(delta, [1, 0, 1, 0])

    assert v.transform(
        ["unseen_unique_token"]
    ).nnz == 0

    p = model.predict_proba(delta)[:, 1]
    q = model.predict_proba(-delta)[:, 1]

    assert np.allclose(
        p + q, 1.0,
        atol=1e-12,
        rtol=0
    )

    print("[PASS] Training-only vocabulary test")
    print("[PASS] Directional probability test")


def run(dataset, pool, sources, output):

    started = time.perf_counter()

    s = json.loads(
        (dataset / "summary.json").read_text()
    )

    assert s["development_pilot_allowed"]

    pair_file = dataset / "pairs_k1.jsonl"

    pair_digest = sha(pair_file.read_bytes())

    assert pair_digest == \
        s["file_hashes"][pair_file.name]

    assert pair_digest == (
        "6aca6c6b9d6d0cc014b030148ab26c6da"
        "988b32eeb8fa5152a78b1e467ba5ada"
    )

    pool_file = pool / "candidate_pool.jsonl"

    pool_digest = sha(pool_file.read_bytes())

    assert pool_digest == (
        "2ad9fb5a231039a409ccb4872eef43f93"
        "b5de378f8cd9bd9e805997f2eb5da42"
    )

    pairs = {
        "train": [],
        "validation": []
    }

    required = set()
    role_hashes = defaultdict(set)

    skipped_test = 0

    for r in rows(pair_file):

        role = r["fold_roles"][0]

        if role == "test":
            skipped_test += 1
            continue

        assert role in pairs

        pairs[role].append(r)

        for side in ("left", "right"):

            key = (
                r["problem_id"],
                r["language"],
                r[side + "_id"]
            )

            required.add(key)

            role_hashes[role].add(
                r[side + "_sha256"]
            )

    assert len(pairs["train"]) == 24895
    assert len(pairs["validation"]) == 6250
    assert skipped_test == 7905

    assert not (
        role_hashes["train"]
        & role_hashes["validation"]
    )

    print("[PASS] Train/validation source disjointness")
    print("[PASS] Test records excluded from feature extraction")

    metadata = {}

    for r in rows(pool_file):

        for x in r["accepted"] + r["wrong_answer"]:

            key = (
                r["problem_id"],
                r["language"],
                x["submission_id"]
            )

            if key not in required:
                continue

            assert key not in metadata
            metadata[key] = x

    assert set(metadata) == required

    documents = {}
    key_hashes = {}

    source_root = sources.resolve()

    print(
        f"Verifying {len(metadata)} source records",
        flush=True
    )

    for i, (key, x) in enumerate(
        sorted(metadata.items()), 1
    ):

        path = (
            source_root / x["source_path"]
        ).resolve()

        assert path.is_relative_to(source_root)

        raw = path.read_bytes()

        assert sha(raw) == x["raw_sha256"], path

        code = raw.decode("utf-8").strip()

        h = sha(code.encode("utf-8"))

        assert h == x["code_sha256"], path

        key_hashes[key] = h

        if h in documents:
            assert documents[h] == code
        else:
            documents[h] = code

        if i % 5000 == 0:
            print(
                f"Verified {i}/{len(metadata)} sources",
                flush=True
            )

    for role, records in pairs.items():

        for r in records:

            for side in ("left", "right"):

                key = (
                    r["problem_id"],
                    r["language"],
                    r[side + "_id"]
                )

                assert key_hashes[key] == \
                    r[side + "_sha256"]

    assert set(documents) == (
        role_hashes["train"]
        | role_hashes["validation"]
    )

    print("[PASS] All source hashes verified")

    train_ids = sorted(role_hashes["train"])
    validation_ids = sorted(role_hashes["validation"])

    v = vectorizer()

    print(
        f"Fitting TF-IDF on {len(train_ids)} "
        "unique training programs",
        flush=True
    )

    train_matrix = v.fit_transform(
        documents[h] for h in train_ids
    )

    validation_matrix = v.transform(
        documents[h] for h in validation_ids
    )

    assert train_matrix.shape[1] == \
        validation_matrix.shape[1]

    assert 0 < len(v.vocabulary_) <= 100000

    assert np.isfinite(train_matrix.data).all()
    assert np.isfinite(validation_matrix.data).all()

    print("Vocabulary size:", len(v.vocabulary_))

    def pair_features(records, ids, matrix):

        index = {
            h: i for i, h in enumerate(ids)
        }

        left = np.asarray([
            index[r["left_sha256"]]
            for r in records
        ])

        right = np.asarray([
            index[r["right_sha256"]]
            for r in records
        ])

        x = (
            matrix[right] - matrix[left]
        ).tocsr()

        x.eliminate_zeros()

        y = np.asarray([
            r["label"] for r in records
        ], dtype=np.int64)

        assert set(y) == {0, 1}

        return x, y

    xt, yt = pair_features(
        pairs["train"],
        train_ids,
        train_matrix
    )

    xv, yv = pair_features(
        pairs["validation"],
        validation_ids,
        validation_matrix
    )

    print("Training matrix:", xt.shape)
    print("Training nonzero features:", xt.nnz)

    model = classifier()

    print("Fitting logistic regression", flush=True)

    with warnings.catch_warnings():

        warnings.simplefilter(
            "error", ConvergenceWarning
        )

        model.fit(xt, yt)

    prob = model.predict_proba(xv)[:, 1]

    swapped = model.predict_proba(-xv)[:, 1]

    swap_error = float(
        np.max(np.abs(prob + swapped - 1.0))
    )

    assert swap_error <= 1e-12

    pred = (prob > 0.5).astype(int)

    languages = np.asarray([
        r["language"]
        for r in pairs["validation"]
    ])

    def metrics(mask):

        return {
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
            "roc_auc": (
                float(roc_auc_score(
                    yv[mask], prob[mask]
                ))
                if len(set(yv[mask])) == 2
                else None
            ),
            "ties": int(
                np.sum(prob[mask] == 0.5)
            )
        }

    per_language = {
        lang: metrics(languages == lang)
        for lang in sorted(set(languages))
    }

    overall = metrics(
        np.ones(len(yv), dtype=bool)
    )

    assert len(per_language) == 6

    output.mkdir(parents=True, exist_ok=False)

    joblib.dump(
        {
            "vectorizer": v,
            "classifier": model
        },
        output / "model.joblib",
        compress=3
    )

    predictions = output / "validation_predictions.jsonl"

    with predictions.open("w", encoding="utf-8") as f:

        for i, r in enumerate(pairs["validation"]):

            f.write(json.dumps({
                "pair_id": r["pair_id"],
                "problem_id": r["problem_id"],
                "component_id": r["component_id"],
                "language": r["language"],
                "slot": r["slot"],
                "label": int(yv[i]),
                "prediction": int(pred[i]),
                "probability_right_accepted":
                    float(prob[i]),
                "role": "validation"
            }, sort_keys=True) + "\n")

    report = {
        "baseline": "directional_tfidf",
        "purpose": "development_pilot",
        "sklearn_version": sklearn.__version__,
        "dataset_sha256": pair_digest,
        "candidate_pool_sha256": pool_digest,
        "fold": 0,
        "reuse_limit": 1,
        "seed": 42,
        "training_pairs": len(yt),
        "validation_pairs": len(yv),
        "test_pairs_not_evaluated": skipped_test,
        "verified_source_records": len(metadata),
        "unique_training_programs": len(train_ids),
        "unique_validation_programs": len(validation_ids),
        "vocabulary_size": len(v.vocabulary_),
        "training_matrix_shape": list(xt.shape),
        "training_matrix_nnz": int(xt.nnz),
        "classifier_iterations": int(model.n_iter_[0]),
        "classifier_C": 1.0,
        "validation_accuracy": overall["accuracy"],
        "validation_macro_f1": overall["macro_f1"],
        "validation_roc_auc": overall["roc_auc"],
        "validation_ties": overall["ties"],
        "tie_policy": "predict_label_0",
        "per_language": per_language,
        "zero_feature_validation_pairs": int(
            np.sum(xv.getnnz(axis=1) == 0)
        ),
        "maximum_swap_probability_error": swap_error,
        "vectorizer_fit_training_only": True,
        "test_evaluated": False,
        "elapsed_seconds": time.perf_counter() - started,
        "file_hashes": {
            p.name: sha(p.read_bytes())
            for p in sorted(output.iterdir())
            if p.is_file()
        }
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True)
        + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] Source provenance verified")
    print("[PASS] Training-only vocabulary and IDF")
    print("[PASS] Directional classifier")
    print("[PASS] Validation predictions preserved")
    print("[PASS] Held-out test not evaluated")


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in (
        "dataset", "pool",
        "sources", "output"
    ):
        p.add_argument("--" + name, type=Path)

    p.add_argument("--self-test", action="store_true")

    a = p.parse_args()

    if a.self_test:
        self_test()

    else:
        args = vars(a)
        args.pop("self_test")

        if any(v is None for v in args.values()):
            p.error("All input and output paths required")

        run(**args)
