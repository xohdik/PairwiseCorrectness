"""Fixed-epoch neural evaluation of controlled training exposure."""
import os as _pairwise_os

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from torch import nn

import train_pairwise_pilot as pilot
import train_cross_attention_pilot as cross
import controlled_leakage_pilot as leakage


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

ARMS = (
    AUDIT / "controlled_leakage_pilot_20261205_200453"
)

REUSE = (1, 2, 3, 5)

RATES = (0, 25, 50, 75, 100)

MODELS = ("M1", "XTrue")

EPOCHS = 10
SEED = 42
BATCH = 128

LR = 3e-4
WEIGHT_DECAY = 1e-4


def keys(r):

    return (
        "code:" + r["left_sha256"],
        "code:" + r["right_sha256"],
        "specification:" + r["specification_sha256"]
    )


def load_inventory(device):

    x, c, arrays, records = pilot.load_data(device)

    lookup = {}
    roles = {}

    for role in ("train", "validation"):

        indices, labels = arrays[role]

        assert len(indices) == len(records[role])

        ids = indices.cpu().tolist()

        ys = labels.cpu().tolist()

        for r, row, label in zip(
            records[role], ids, ys
        ):

            assert r["label"] == label

            for key, index in zip(keys(r), row):

                assert lookup.setdefault(
                    key, index
                ) == index

                assert roles.setdefault(
                    key, role
                ) == role

    assert len(lookup) == 63986
    assert len(set(lookup.values())) == 63986

    print("[PASS] Complete development cache alignment")

    return x, c, lookup, roles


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


def tensors(records, lookup, device):

    return (
        torch.tensor(
            [
                [lookup[key] for key in keys(r)]
                for r in records
            ],
            dtype=torch.long,
            device=device
        ),
        torch.tensor(
            [r["label"] for r in records],
            dtype=torch.float32,
            device=device
        )
    )


def make_model(name):

    if name == "M1":

        return pilot.PairwiseModel(
            "first", False
        )

    if name == "XTrue":

        return cross.CrossAttentionModel(
            "cross_attention", True
        )

    raise ValueError(name)


def train_arm(
    root, name, k, rate,
    x, c, lookup, roles, device
):

    started = time.perf_counter()

    train, targets, manifest, arm = load_arm(
        k, rate
    )

    donor_ids = set(
        manifest["donor_pair_ids"]
    )

    for r in train:

        expected_role = (
            "validation"
            if r["pair_id"] in donor_ids
            else "train"
        )

        assert all(
            roles[key] == expected_role
            for key in keys(r)
        )

    for r in targets:

        assert all(
            roles[key] == "validation"
            for key in keys(r)
        )

    train_ids, train_y = tensors(
        train, lookup, device
    )

    target_ids, target_y = tensors(
        targets, lookup, device
    )

    pilot.seed_everything(SEED)

    model = make_model(name).to(device)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    output = root / name / f"k{k}_exposure{rate}"

    output.mkdir(
        parents=True, exist_ok=False
    )

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        order = torch.randperm(
            len(train_y),
            generator=generator
        )

        total = 0.0
        count = 0

        for start in range(
            0, len(order), BATCH
        ):

            index = order[
                start:start+BATCH
            ].to(device)

            ids = train_ids[index]
            y = train_y[index]

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = pilot.forward_indices(
                model, x, c, ids
            )

            loss = (
                nn.functional
                .binary_cross_entropy_with_logits(
                    logits, y
                )
            )

            assert torch.isfinite(loss)

            loss.backward()

            grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )
            )

            assert torch.isfinite(grad_norm)

            optimizer.step()

            total += float(
                loss.detach()
            ) * len(y)

            count += len(y)

        assert count == 24895

        history.append({
            "epoch": epoch,
            "training_loss": total / count
        })

        print(
            f"{name} k={k} exposure={rate:3d}% "
            f"epoch={epoch:02d} "
            f"train_loss={total/count:.5f}",
            flush=True
        )

    # Evaluation targets are accessed only after
    # completing all predetermined training epochs.

    model.eval()

    result, probability, swap = pilot.evaluate(
        model, x, c,
        target_ids, target_y,
        check_swap=True
    )

    probability = np.asarray(probability)

    assert probability.shape == (1250,)
    assert np.isfinite(probability).all()
    assert np.all(probability >= 0)
    assert np.all(probability <= 1)

    assert swap <= 1e-5

    prediction_path = (
        output / "predictions.jsonl"
    )

    with prediction_path.open(
        "w", encoding="utf-8"
    ) as f:

        for r, p in zip(
            targets, probability
        ):

            record = {
                "pair_id": r["pair_id"],
                "problem_id": r["problem_id"],
                "component_id":
                    r["component_id"],
                "language": r["language"],
                "label": r["label"],
                "probability_right_accepted":
                    float(p),
                "role":
                    "development_evaluation"
            }

            f.write(json.dumps(
                record, sort_keys=True
            ) + "\n")

    pilot.save(
        output / "history.json",
        history
    )

    torch.save(
        {
            key: value.detach().cpu()
            for key, value
            in model.state_dict().items()
        },
        output / "final_model.pt"
    )

    summary = {
        "model": name,
        "reuse_limit": k,
        "exposure_percentage": rate,
        "training_seed": SEED,
        "fixed_epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "trainable_parameters": parameters,
        "training_pairs": len(train),
        "evaluation_pairs": len(targets),
        "evaluation_used_for_selection": False,
        "observed_exposure":
            arm["observed_exposure"],
        "arm_manifest_sha256":
            arm["arm_manifest_sha256"],
        "dataset_summary_sha256":
            pilot.sha(
                pilot.DATASET / "summary.json"
            ),
        "cache_summary_sha256":
            pilot.sha(
                pilot.CACHE / "summary.json"
            ),
        "script_sha256": pilot.sha(
            Path(__file__)
        ),
        "cross_attention_script_sha256":
            pilot.sha(Path(cross.__file__)),
        "metrics": result,
        "maximum_swap_probability_error":
            float(swap),
        "elapsed_seconds":
            time.perf_counter() - started,
        "test_evaluated": False,
        "file_hashes": {
            p.name: pilot.sha(p)
            for p in sorted(output.iterdir())
            if p.is_file()
        }
    }

    pilot.save(
        output / "summary.json",
        summary
    )

    print(
        f"[PASS] {name} k={k} "
        f"exposure={rate}% "
        f"F1={result['macro_f1']:.4f}",
        flush=True
    )

    del model, optimizer


def run(root, name):

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = False

    x, c, lookup, roles = load_inventory(
        device
    )

    for k in REUSE:

        for rate in RATES:

            # Completed arms can be resumed without
            # repeating already verified training.

            output = (
                root / name
                / f"k{k}_exposure{rate}"
            )

            if (output / "summary.json").exists():

                report = pilot.load(
                    output / "summary.json"
                )

                assert report["model"] == name
                assert report["reuse_limit"] == k
                assert report[
                    "exposure_percentage"
                ] == rate

                assert report["fixed_epochs"] == EPOCHS

                for filename, expected in report[
                    "file_hashes"
                ].items():

                    assert pilot.sha(
                        output / filename
                    ) == expected

                print("[PASS] Existing arm verified", output)

                continue

            train_arm(
                root, name, k, rate,
                x, c, lookup, roles, device
            )

    print("[PASS] All twenty neural arms completed", name)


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


def compare(root):

    results = []

    for k in REUSE:

        probabilities = {}
        metrics = {}
        reference = None

        for rate in RATES:

            _, targets, manifest, arm = load_arm(
                k, rate
            )

            identity = [
                (
                    r["pair_id"],
                    r["label"],
                    r["component_id"]
                )
                for r in targets
            ]

            if reference is None:
                reference = identity

            assert identity == reference

            directory = ARMS / f"k{k}_exposure{rate}"

            lexical = list(pilot.rows(
                directory / "predictions.jsonl"
            ))

            assert [
                (
                    r["pair_id"],
                    r["label"],
                    r["component_id"]
                )
                for r in lexical
            ] == reference

            y = np.asarray([
                r["label"] for r in targets
            ])

            for name, field in (
                ("TFIDF", "tfidf_probability"),
                ("Entity", "entity_probability")
            ):

                probabilities[(name, rate)] = (
                    np.asarray([
                        r[field] for r in lexical
                    ])
                )

            for name in MODELS:

                path = (
                    root / name
                    / f"k{k}_exposure{rate}"
                )

                report = pilot.load(
                    path / "summary.json"
                )

                assert report["model"] == name
                assert report["reuse_limit"] == k
                assert report[
                    "exposure_percentage"
                ] == rate

                assert report[
                    "arm_manifest_sha256"
                ] == arm["arm_manifest_sha256"]

                assert report["fixed_epochs"] == EPOCHS

                assert report[
                    "evaluation_used_for_selection"
                ] is False

                assert report["test_evaluated"] is False

                for filename, expected in report[
                    "file_hashes"
                ].items():

                    assert pilot.sha(
                        path / filename
                    ) == expected

                pred = list(pilot.rows(
                    path / "predictions.jsonl"
                ))

                assert [
                    (
                        r["pair_id"],
                        r["label"],
                        r["component_id"]
                    )
                    for r in pred
                ] == reference

                probabilities[(name, rate)] = (
                    np.asarray([
                        r["probability_right_accepted"]
                        for r in pred
                    ])
                )

        for key, p in probabilities.items():

            metrics[key] = leakage.metrics(
                y, p
            )

        samples, n = component_bootstrap(
            y,
            probabilities,
            [r[2] for r in reference]
        )

        print(f"\n===== REUSE LIMIT {k} =====")

        for name in (
            "TFIDF", "Entity", "M1", "XTrue"
        ):

            base = metrics[
                (name, 0)
            ]["macro_f1"]

            for rate in RATES:

                key = (name, rate)

                m = metrics[key]

                delta = m["macro_f1"] - base

                lo, hi = np.quantile(
                    samples[key]
                    - samples[(name, 0)],
                    [0.025, 0.975]
                )

                point_lo, point_hi = np.quantile(
                    samples[key],
                    [0.025, 0.975]
                )

                record = {
                    "model": name,
                    "reuse_limit": k,
                    "exposure_percentage": rate,
                    "evaluation_pairs": len(y),
                    "evaluation_components": n,
                    **m,
                    "macro_f1_interval": [
                        float(point_lo),
                        float(point_hi)
                    ],
                    "delta_from_zero_exposure":
                        float(delta),
                    "paired_delta_interval": [
                        float(lo), float(hi)
                    ]
                }

                results.append(record)

                print(
                    f"{name:8s} "
                    f"exposure={rate:3d}% "
                    f"F1={m['macro_f1']:.4f} "
                    f"delta={delta:+.4f} "
                    f"CI=[{lo:+.4f},{hi:+.4f}]"
                )

    assert len(results) == 80

    pilot.save(
        root / "comparison.json",
        {
            "purpose":
                "controlled_training_exposure",
            "bootstrap_seed": 2026,
            "bootstrap_replicates": 2000,
            "bootstrap_unit":
                "connected_component",
            "neural_training_epochs": EPOCHS,
            "neural_training_seed": SEED,
            "results": results,
            "test_evaluated": False
        }
    )

    print("[PASS] All forty neural arms verified")
    print("[PASS] Exact lexical/neural target alignment")
    print("[PASS] Paired component bootstrap completed")
    print("[PASS] No evaluation-based checkpoint selection")
    print("[PASS] No held-out test evaluation")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model", choices=MODELS
    )

    parser.add_argument(
        "--output", type=Path,
        required=True
    )

    parser.add_argument(
        "--compare", action="store_true"
    )

    args = parser.parse_args()

    if args.compare:

        compare(args.output)

    else:

        assert args.model

        run(args.output, args.model)
