"""Training-seed robustness of matched dependency ablations."""
import os as _pairwise_os

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_dependency_pilot as dep


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

ORIGINAL = (
    AUDIT / "dependency_training_pilot_20261205_231223"
)

SEEDS = (42, 123, 456, 789, 2026)

NEW_SEEDS = SEEDS[1:]

CONTRASTS = (
    ("G-HDF", "G-HDF-Rewire"),
    ("G-HDF", "G-Seq"),
    ("G-HDF-Rewire", "G-Seq"),
    ("G-AST", "G-Seq"),
    ("G-AST-HDF", "G-AST"),
    ("G-AST-HDF", "G-HDF"),
    ("G-HDF", "G-AST")
)


def seed_path(root, seed):

    if seed == 42:
        return ORIGINAL

    return root / f"seed{seed}"


def describe(values):

    x = np.asarray(values, dtype=float)

    return {
        "mean": float(x.mean()),
        "sample_sd": float(x.std(ddof=1)),
        "minimum": float(x.min()),
        "maximum": float(x.max()),
        "values": x.tolist()
    }


def verify_run(root, seed, mode, validation):

    directory = seed_path(root, seed)

    path = directory / mode

    summary = dep.load(
        path / "summary.json"
    )

    expected = {
        "model": mode,
        "training_seed": seed,
        "fixed_epochs": dep.EPOCHS,
        "batch_size": dep.BATCH,
        "learning_rate": dep.LR,
        "weight_decay": dep.WD,
        "trainable_parameters": 157954,
        "training_pairs": 12045,
        "validation_pairs": 3020,
        "evaluation_used_for_selection": False,
        "test_evaluated": False
    }

    for field, value in expected.items():

        assert summary[field] == value, (
            seed, mode, field
        )

    assert summary["manifest_sha256"] == dep.sha(
        directory / "manifest.json"
    )

    assert summary["script_sha256"] == dep.sha(
        Path(dep.__file__)
    )

    for filename, digest in summary[
        "file_hashes"
    ].items():

        assert dep.sha(path / filename) == digest

    history = dep.load(
        path / "history.json"
    )

    assert [
        r["epoch"] for r in history
    ] == list(range(1, dep.EPOCHS + 1))

    assert all(
        np.isfinite(r["training_loss"])
        for r in history
    )

    records = list(
        dep.rows(path / "predictions.jsonl")
    )

    assert [
        dep.identity(r) for r in records
    ] == [
        dep.identity(r) for r in validation
    ]

    probability = np.asarray([
        r["probability_right_accepted"]
        for r in records
    ])

    assert probability.shape == (3020,)

    assert np.isfinite(probability).all()

    assert np.all(probability >= 0)

    assert np.all(probability <= 1)

    y = np.asarray([
        r["label"] for r in validation
    ])

    metrics = dep.base.metrics(y, probability)

    for field, value in metrics.items():

        assert abs(
            value - summary["metrics"][field]
        ) <= 1e-10

    assert summary[
        "maximum_swap_probability_error"
    ] <= 1e-5

    return summary, probability


def prepare(root):

    dep.SEED = 42

    train, validation = dep.manifest(ORIGINAL)

    original_hashes = set()

    for mode in dep.MODES:

        summary, _ = verify_run(
            root, 42, mode, validation
        )

        original_hashes.add(
            summary["initial_model_sha256"]
        )

    assert len(original_hashes) == 1

    print("[PASS] All five original seed-42 runs verified")

    original_manifest = dep.load(
        ORIGINAL / "manifest.json"
    )

    for seed in NEW_SEEDS:

        directory = seed_path(root, seed)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        dep.SEED = seed

        a, b = dep.manifest(directory)

        assert [
            dep.identity(r) for r in a
        ] == [
            dep.identity(r) for r in train
        ]

        assert [
            dep.identity(r) for r in b
        ] == [
            dep.identity(r) for r in validation
        ]

        assert dep.load(
            directory / "manifest.json"
        ) == original_manifest

    dep.save(
        root / "experiment_plan.json",
        {
            "seeds": list(SEEDS),
            "new_seeds": list(NEW_SEEDS),
            "architectures": list(dep.MODES),
            "original_run": str(ORIGINAL),
            "original_manifest_sha256":
                dep.sha(ORIGINAL / "manifest.json"),
            "trainer_sha256":
                dep.sha(Path(dep.__file__)),
            "primary_contrast":
                list(CONTRASTS[0]),
            "additional_runs": 20,
            "total_runs": 25,
            "test_evaluated": False
        }
    )

    print("[PASS] Identical populations across all five seeds")
    print("[PASS] Twenty additional conditions prepared")


def worker(root, worker_id):

    assert torch.cuda.is_available()

    torch.backends.cuda.matmul.allow_tf32 = False

    device = torch.device("cuda:0")

    plan = dep.load(
        root / "experiment_plan.json"
    )

    assert plan["trainer_sha256"] == dep.sha(
        Path(dep.__file__)
    )

    # Cache loaded only once per GPU.

    store = dep.GraphStore(device)

    conditions = [
        (seed, mode)
        for seed in NEW_SEEDS
        for mode in dep.MODES
    ]

    assigned = conditions[worker_id::2]

    assert len(assigned) == 10

    for seed, mode in assigned:

        dep.SEED = seed

        directory = seed_path(root, seed)

        train, validation = dep.manifest(
            directory
        )

        path = directory / mode

        if (path / "summary.json").exists():

            verify_run(
                root, seed, mode, validation
            )

            print(
                "[PASS] Existing verified condition",
                seed, mode,
                flush=True
            )

            continue

        if path.exists():

            raise RuntimeError(
                f"Incomplete previous condition: {path}. "
                "Inspect and archive it before retrying."
            )

        print(
            f"\n===== SEED {seed}: {mode} =====",
            flush=True
        )

        dep.train_model(
            directory,
            mode,
            store,
            train,
            validation
        )

        verify_run(
            root, seed, mode, validation
        )

    print(
        f"[PASS] Worker {worker_id}: "
        "ten additional conditions verified",
        flush=True
    )


def compare(root):

    dep.SEED = 42

    _, validation = dep.manifest(ORIGINAL)

    y = np.asarray([
        r["label"] for r in validation
    ])

    components = [
        r["component_id"] for r in validation
    ]

    probabilities = {}

    summaries = {}

    initialization_hashes = {}

    for seed in SEEDS:

        seed_hashes = set()

        directory = seed_path(root, seed)

        assert dep.load(
            directory / "manifest.json"
        ) == dep.load(
            ORIGINAL / "manifest.json"
        )

        for mode in dep.MODES:

            summary, p = verify_run(
                root, seed, mode, validation
            )

            probabilities[(seed, mode)] = p

            summaries[(seed, mode)] = summary

            seed_hashes.add(
                summary["initial_model_sha256"]
            )

        assert len(seed_hashes) == 1

        initialization_hashes[str(seed)] = (
            next(iter(seed_hashes))
        )

    assert len(probabilities) == 25

    assert len(set(
        initialization_hashes.values()
    )) == 5

    print("[PASS] Matched initialization within every seed")
    print("[PASS] Distinct initialization across seeds")

    metrics = {
        key: dep.base.metrics(y, p)
        for key, p in probabilities.items()
    }

    model_results = {}

    print("\n===== FIVE-SEED PERFORMANCE =====")

    for mode in dep.MODES:

        model_results[mode] = {}

        for field in (
            "accuracy", "macro_f1", "roc_auc"
        ):

            model_results[mode][field] = describe([
                metrics[(seed, mode)][field]
                for seed in SEEDS
            ])

        f = model_results[mode]["macro_f1"]

        auc = model_results[mode]["roc_auc"]

        print(
            f"{mode:13s} "
            f"F1={f['mean']:.4f}"
            f"+/-{f['sample_sd']:.4f} "
            f"AUC={auc['mean']:.4f}"
            f"+/-{auc['sample_sd']:.4f}"
        )

    # Resample the same evaluation components
    # jointly across all architectures and seeds.
    #
    # This interval is conditional on the five
    # observed training seeds, not a population
    # interval over every possible initialization.

    samples, n_components = (
        dep.neural.component_bootstrap(
            y, probabilities, components
        )
    )

    contrast_results = []

    print("\n===== FIVE-SEED PAIRED CONTRASTS =====")

    for first, second in CONTRASTS:

        seed_deltas = [
            metrics[(seed, first)]["macro_f1"]
            - metrics[(seed, second)]["macro_f1"]
            for seed in SEEDS
        ]

        bootstrap_mean = np.mean(
            np.stack([
                samples[(seed, first)]
                - samples[(seed, second)]
                for seed in SEEDS
            ]),
            axis=0
        )

        lo, hi = np.quantile(
            bootstrap_mean, [.025, .975]
        )

        variation = describe(seed_deltas)

        contrast_results.append({
            "first": first,
            "second": second,
            "seedwise_differences": variation,
            "paired_component_interval":
                [float(lo), float(hi)],
            "positive_seeds": int(
                np.sum(
                    np.asarray(seed_deltas) > 0
                )
            ),
            "negative_seeds": int(
                np.sum(
                    np.asarray(seed_deltas) < 0
                )
            )
        })

        print(
            f"{first} - {second}: "
            f"mean={variation['mean']:+.4f} "
            f"seed_SD={variation['sample_sd']:.4f} "
            f"CI=[{lo:+.4f},{hi:+.4f}]"
        )

        print(
            "  Seed differences:",
            ", ".join(
                f"{x:+.4f}" for x in seed_deltas
            )
        )

    print("\n===== PER-LANGUAGE ROBUSTNESS =====")

    language_results = {}

    for language in dep.LANGUAGES:

        mask = np.asarray([
            r["language"] == language
            for r in validation
        ])

        language_results[language] = {
            "pairs": int(mask.sum()),
            "models": {}
        }

        for mode in dep.MODES:

            values = [
                dep.base.metrics(
                    y[mask],
                    probabilities[(seed, mode)][mask]
                )["macro_f1"]
                for seed in SEEDS
            ]

            stats = describe(values)

            language_results[language][
                "models"
            ][mode] = stats

            print(
                f"{language:8s} "
                f"{mode:13s} "
                f"F1={stats['mean']:.4f}"
                f"+/-{stats['sample_sd']:.4f}"
            )

    dep.save(
        root / "comparison.json",
        {
            "purpose":
                "training_seed_structural_robustness",
            "seeds": list(SEEDS),
            "training_runs": 25,
            "additional_runs": 20,
            "training_pairs": 12045,
            "validation_pairs": 3020,
            "validation_components": n_components,
            "initialization_hashes":
                initialization_hashes,
            "models": model_results,
            "contrasts": contrast_results,
            "per_language": language_results,
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 2026,
            "bootstrap_unit": "connected_component",
            "interval_interpretation":
                "conditional_on_five_training_seeds",
            "individual_runs": [
                summaries[(seed, mode)]
                for seed in SEEDS
                for mode in dep.MODES
            ],
            "semantic_correctness_certified": False,
            "test_evaluated": False
        }
    )

    print("[PASS] All 25 model conditions verified")
    print("[PASS] Five training seeds reconciled")
    print("[PASS] Identical evaluation targets")
    print("[PASS] All 250 epoch observations retained")
    print("[PASS] Joint paired component resampling")
    print("[PASS] Original seed-42 artifacts retained")
    print("[PASS] No held-out test evaluation")
    print("Output:", root)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=("prepare", "worker", "compare"),
        required=True
    )

    parser.add_argument(
        "--worker",
        type=int,
        choices=(0, 1)
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    if args.stage == "prepare":

        prepare(args.output)

    elif args.stage == "worker":

        assert args.worker is not None

        worker(args.output, args.worker)

    else:

        compare(args.output)
