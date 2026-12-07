"""Matched training exposure and accepted-program reuse pilot."""
import os as _pairwise_os

import argparse
import hashlib
import json
import time

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

DATASET = (
    AUDIT / "primary_cohort_v1_20261204_154801"
)

CACHE = (
    AUDIT / "embedding_cache_fold0_v1_20261204_161409"
)

SOURCE = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/data')
).resolve()

SEED = 2026

REUSE = (1, 2, 3, 5)

RATES = (0, 25, 50, 75, 100)


def sha(data):

    return hashlib.sha256(data).hexdigest()


def file_sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def load(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save(path, data):

    path.write_text(
        json.dumps(
            data, indent=2, sort_keys=True
        ) + "\n",
        encoding="utf-8"
    )


def rows(path):

    with path.open(encoding="utf-8") as f:

        for line in f:

            yield json.loads(line)


def group(r):

    return (
        r["problem_id"],
        r["language"]
    )


def stratum(r):

    return (
        r["language"],
        r["label"]
    )


def rank(value):

    return sha(
        json.dumps(
            [SEED, value],
            sort_keys=True
        ).encode()
    )


def hashes(r):

    return (
        r["left_sha256"],
        r["right_sha256"]
    )


def metrics(y, prob):

    pred = (prob > 0.5).astype(int)

    return {
        "pairs": len(y),
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(
                y, pred,
                average="macro",
                labels=[0, 1],
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y, prob)
        ),
        "ties": int(
            np.sum(prob == 0.5)
        )
    }


def load_source_inventory():

    summary = load(
        CACHE / "summary.json"
    )

    plan = load(CACHE / "plan.json")

    assert file_sha(
        CACHE / "plan.json"
    ) == summary["plan_sha256"]

    assert summary["test_encoded"] is False

    sources = {}
    roles = {}

    for shard in (0, 1):

        path = CACHE / f"manifest_{shard}.json"

        assert file_sha(path) == (
            plan["manifest_hashes"][path.name]
        )

        for item in load(path):

            if item["kind"] != "code":

                continue

            role = item["role"]

            assert role in (
                "train", "validation"
            )

            key = item["source_sha256"]

            assert key not in sources

            alias = item["aliases"][0]

            path = (
                SOURCE / alias["source_path"]
            ).resolve()

            assert path.is_relative_to(SOURCE)

            raw = path.read_bytes()

            assert sha(raw) == (
                alias["raw_sha256"]
            )

            text = raw.decode("utf-8").strip()

            assert sha(text.encode()) == key

            sources[key] = text
            roles[key] = role

    assert len(sources) == 62263

    print(
        "[PASS] Development source inventory verified",
        flush=True
    )

    return sources, roles


def load_regime(k):

    summary = load(
        DATASET / "summary.json"
    )

    path = DATASET / f"pairs_k{k}.jsonl"

    assert file_sha(path) == (
        summary["file_hashes"][path.name]
    )

    train = []
    validation = defaultdict(dict)

    skipped = 0

    for r in rows(path):

        role = r["fold_roles"][0]

        if role == "test":

            skipped += 1
            continue

        assert r["reuse_limit"] == k

        if role == "train":

            train.append(r)

        elif role == "validation":

            g = group(r)
            slot = r["slot"]

            assert slot not in validation[g]

            validation[g][slot] = r

        else:

            raise ValueError(role)

    assert len(train) == 24895
    assert len(validation) == 1250
    assert skipped == 7905

    assert all(
        set(v) == set(range(5))
        for v in validation.values()
    )

    # Slot 1 is the fixed evaluation target.
    # Slot 0 is the related training donor.
    # Neither selection depends on model performance.

    groups = sorted(
        validation, key=rank
    )

    targets = [
        validation[g][1]
        for g in groups
    ]

    donors = [
        validation[g][0]
        for g in groups
    ]

    target_ids = {
        r["pair_id"] for r in targets
    }

    assert len(target_ids) == 1250

    assert not target_ids.intersection(
        r["pair_id"] for r in donors
    )

    assert not {
        r["component_id"] for r in train
    }.intersection(
        r["component_id"] for r in targets
    )

    assert all(
        a["wrong_answer_id"]
        != b["wrong_answer_id"]
        for a, b in zip(targets, donors)
    )

    if k == 1:

        assert all(
            a["accepted_id"]
            != b["accepted_id"]
            for a, b in zip(targets, donors)
        )

    else:

        assert all(
            a["accepted_id"]
            == b["accepted_id"]
            for a, b in zip(targets, donors)
        )

    return train, targets, donors


def build_arm(train, targets, donors, rate):

    n = len(targets) * rate // 100

    selected = donors[:n]

    available = defaultdict(list)

    for r in train:

        available[stratum(r)].append(r)

    for s in available:

        available[s].sort(
            key=lambda r: rank([
                "remove",
                r["problem_id"],
                r["language"],
                r["slot"]
            ])
        )

    required = Counter(
        stratum(r) for r in selected
    )

    removed = set()

    for s, count in required.items():

        assert len(available[s]) >= count

        removed.update(
            r["pair_id"]
            for r in available[s][:count]
        )

    assert len(removed) == n

    arm = [
        r for r in train
        if r["pair_id"] not in removed
    ] + selected

    assert len(arm) == len(train)

    assert Counter(
        stratum(r) for r in arm
    ) == Counter(
        stratum(r) for r in train
    )

    ids = {
        r["pair_id"] for r in arm
    }

    assert len(ids) == len(arm)

    assert not ids.intersection(
        r["pair_id"] for r in targets
    )

    report = {
        "nominal_donor_percentage": rate,
        "donor_pairs": n,
        "removed_training_pairs": n,
        "training_pairs": len(arm),
        "target_pairs": len(targets),
        "training_strata_preserved": True,
        "target_pair_overlap": 0
    }

    return arm, report


def exposure(train, targets):

    entities = Counter()

    problems = set()
    components = set()
    problem_languages = set()
    specs = set()

    for r in train:

        entities.update(hashes(r))

        problems.add(r["problem_id"])

        components.add(r["component_id"])

        problem_languages.add(group(r))

        specs.add(r["specification_sha256"])

    results = []

    for r in targets:

        a, b = hashes(r)

        left = a in entities
        right = b in entities

        # label=1 means right is accepted.
        accepted = right if r["label"] else left
        wrong = left if r["label"] else right

        results.append({
            "pair_id": r["pair_id"],
            "left_seen": left,
            "right_seen": right,
            "accepted_seen": accepted,
            "wrong_answer_seen": wrong,
            "any_code_seen": left or right,
            "both_codes_seen": left and right,
            "same_problem_language_seen":
                group(r) in problem_languages,
            "same_problem_seen":
                r["problem_id"] in problems,
            "same_component_seen":
                r["component_id"] in components,
            "same_specification_seen":
                r["specification_sha256"] in specs
        })

    n = len(results)

    rates = {}

    for key in results[0]:

        if key == "pair_id":

            continue

        rates[key] = sum(
            r[key] for r in results
        ) / n

    rates["unique_training_code_entities"] = len(
        entities
    )

    return results, rates


def entity_baseline(train, targets):

    accepted = Counter()
    wrong = Counter()

    for r in train:

        a, b = hashes(r)

        if r["label"] == 1:

            a, b = b, a

        accepted[a] += 1
        wrong[b] += 1

    def score(key):

        return (
            (accepted[key] + 1)
            / (accepted[key] + wrong[key] + 2)
        )

    probabilities = []

    for r in targets:

        a, b = hashes(r)

        probabilities.append(
            0.5 + 0.5 * (score(b) - score(a))
        )

    return np.asarray(probabilities)


def train_tfidf(train, targets, sources):

    keys = sorted({
        h for r in train
        for h in hashes(r)
    })

    # Fit vocabulary on this arm's training
    # documents only.

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\w+|[^\w\s]",
        lowercase=False,
        ngram_range=(1, 2),
        min_df=3,
        max_features=100000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32
    )

    train_features = vectorizer.fit_transform(
        sources[h] for h in keys
    )

    lookup = {
        h: i for i, h in enumerate(keys)
    }

    def pair_matrix(records, matrix, index):

        left = [
            index[r["left_sha256"]]
            for r in records
        ]

        right = [
            index[r["right_sha256"]]
            for r in records
        ]

        return matrix[right] - matrix[left]

    x = pair_matrix(
        train, train_features, lookup
    )

    y = np.asarray([
        r["label"] for r in train
    ])

    classifier = LogisticRegression(
        C=1.0,
        fit_intercept=False,
        solver="liblinear",
        max_iter=1000,
        random_state=42
    )

    classifier.fit(x, y)

    assert classifier.n_iter_[0] < 1000

    evaluation_keys = sorted({
        h for r in targets
        for h in hashes(r)
    })

    evaluation_features = vectorizer.transform(
        sources[h]
        for h in evaluation_keys
    )

    evaluation_lookup = {
        h: i
        for i, h in enumerate(evaluation_keys)
    }

    xt = pair_matrix(
        targets,
        evaluation_features,
        evaluation_lookup
    )

    prob = classifier.predict_proba(xt)[:, 1]

    reversed_prob = classifier.predict_proba(
        -xt
    )[:, 1]

    assert np.max(
        np.abs(prob + reversed_prob - 1)
    ) <= 1e-8

    return prob


def run(output):

    output.mkdir(
        parents=True, exist_ok=False
    )

    sources, roles = load_source_inventory()

    reports = []
    reference_targets = None

    for k in REUSE:

        train, targets, donors = load_regime(k)

        identity = [
            (
                group(r),
                r["wrong_answer_id"],
                r["label"]
            )
            for r in targets
        ]

        if reference_targets is None:

            reference_targets = identity

        else:

            assert identity == reference_targets

        for r in train:

            assert all(
                roles[h] == "train"
                for h in hashes(r)
            )

        for r in targets + donors:

            assert all(
                roles[h] == "validation"
                for h in hashes(r)
            )

        y = np.asarray([
            r["label"] for r in targets
        ])

        for rate in RATES:

            started = time.perf_counter()

            root = output / f"k{k}_exposure{rate}"

            root.mkdir(exist_ok=False)

            arm, design = build_arm(
                train, targets, donors, rate
            )

            records, observed = exposure(
                arm, targets
            )

            if rate == 0:

                assert observed[
                    "any_code_seen"
                ] == 0

                assert observed[
                    "same_component_seen"
                ] == 0

                assert observed[
                    "same_specification_seen"
                ] == 0

            if rate == 100 and k > 1:

                assert observed[
                    "accepted_seen"
                ] == 1

            entity_prob = entity_baseline(
                arm, targets
            )

            tfidf_prob = train_tfidf(
                arm, targets, sources
            )

            prediction_path = (
                root / "predictions.jsonl"
            )

            with prediction_path.open(
                "w", encoding="utf-8"
            ) as f:

                for i, (r, e) in enumerate(
                    zip(targets, records)
                ):

                    record = {
                        **e,
                        "problem_id":
                            r["problem_id"],
                        "component_id":
                            r["component_id"],
                        "language":
                            r["language"],
                        "label": r["label"],
                        "role":
                            "development_evaluation",
                        "tfidf_probability":
                            float(tfidf_prob[i]),
                        "entity_probability":
                            float(entity_prob[i])
                    }

                    f.write(json.dumps(
                        record, sort_keys=True
                    ) + "\n")

            plan_path = root / "arm_manifest.json"

            save(plan_path, {
                "training_pair_ids": [
                    r["pair_id"] for r in arm
                ],
                "evaluation_pair_ids": [
                    r["pair_id"] for r in targets
                ],
                "donor_pair_ids": [
                    r["pair_id"]
                    for r in donors[
                        :design["donor_pairs"]
                    ]
                ]
            })

            report = {
                "reuse_limit": k,
                "design": design,
                "observed_exposure": observed,
                "tfidf": metrics(
                    y, tfidf_prob
                ),
                "entity_baseline": metrics(
                    y, entity_prob
                ),
                "prediction_sha256":
                    file_sha(prediction_path),
                "arm_manifest_sha256":
                    file_sha(plan_path),
                "elapsed_seconds":
                    time.perf_counter() - started,
                "test_evaluated": False
            }

            save(root / "summary.json", report)

            reports.append(report)

            print(
                f"k={k} "
                f"donors={rate:3d}% "
                f"code_seen="
                f"{observed['any_code_seen']:.4f} "
                f"problem_seen="
                f"{observed['same_problem_seen']:.4f} "
                f"TFIDF={report['tfidf']['macro_f1']:.4f} "
                f"Entity={report['entity_baseline']['macro_f1']:.4f}",
                flush=True
            )

    assert len(reports) == 20

    save(output / "comparison.json", {
        "purpose":
            "exploratory_matched_training_exposure",
        "sampling_seed": SEED,
        "conditions": reports,
        "test_evaluated": False
    })

    print("[PASS] All twenty experimental arms completed")
    print("[PASS] Training strata preserved")
    print("[PASS] Evaluation targets excluded from training")
    print("[PASS] Reserved test population untouched")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output", type=Path,
        required=True
    )

    run(p.parse_args().output)
