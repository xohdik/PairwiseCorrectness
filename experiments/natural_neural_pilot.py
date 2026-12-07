"""Neural replication under repeated natural partition protocols."""
import os as _pairwise_os

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_pairwise_pilot as pilot
import controlled_leakage_pilot as base
import neural_leakage_pilot as neural
import natural_split_pilot as natural


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

SPLITS = AUDIT / "natural_split_pilot_20261205_213123"

MODELS = ("M1", "XTrue")
REUSE = (1, 5)
PROTOCOLS = ("pair", "component")
SEEDS = (42, 123, 456, 789, 2026)

EPOCHS = 10
TRAINING_SEED = 42
BATCH = 128
LR = 3e-4
WEIGHT_DECAY = 1e-4


def conditions():

    return [
        (k, protocol, seed)
        for k in REUSE
        for protocol in PROTOCOLS
        for seed in SEEDS
    ]


def output_path(root, name, k, protocol, seed):

    return (
        root / name / f"k{k}"
        / protocol / f"seed{seed}"
    )


def identity(r):

    return (
        r["pair_id"],
        r["problem_id"],
        r["component_id"],
        r["language"],
        r["slot"],
        r["label"]
    )


def expected_exposure(records):

    """
    Conditional probability that a randomly selected
    evaluation pair has at least one exact code entity
    appearing in another training pair.

    For d other pairs sharing either entity:

        P(exposure) = 1 - P(all d pairs in evaluation)

    Evaluation is sampled uniformly without replacement.
    """

    occurrences = defaultdict(set)

    for i, r in enumerate(records):

        for h in base.hashes(r):

            occurrences[h].add(i)

    n = len(records)
    m = natural.N_EVAL

    assert n == natural.N_TOTAL

    probabilities = []
    sharing_counts = []

    for i, r in enumerate(records):

        a, b = base.hashes(r)

        related = (
            occurrences[a] | occurrences[b]
        ) - {i}

        d = len(related)

        sharing_counts.append(d)

        if d > m - 1:

            p = 1.0

        else:

            unexposed = 1.0

            for j in range(d):

                unexposed *= (
                    (m - 1 - j)
                    / (n - 1 - j)
                )

            p = 1.0 - unexposed

        probabilities.append(p)

    return {
        "expected_exact_code_exposure":
            float(np.mean(probabilities)),
        "unique_code_entities":
            len(occurrences),
        "mean_related_pairs":
            float(np.mean(sharing_counts)),
        "maximum_related_pairs":
            max(sharing_counts)
    }


def partition_balance(train, evaluation):

    languages = sorted({
        r["language"]
        for r in train + evaluation
    })

    train_distribution = {
        lang: sum(
            r["language"] == lang
            for r in train
        ) / len(train)
        for lang in languages
    }

    eval_distribution = {
        lang: sum(
            r["language"] == lang
            for r in evaluation
        ) / len(evaluation)
        for lang in languages
    }

    tv = 0.5 * sum(
        abs(
            train_distribution[lang]
            - eval_distribution[lang]
        )
        for lang in languages
    )

    return {
        "training_language_distribution":
            train_distribution,
        "evaluation_language_distribution":
            eval_distribution,
        "language_total_variation":
            float(tv),
        "training_positive_fraction":
            float(np.mean([
                r["label"] for r in train
            ])),
        "evaluation_positive_fraction":
            float(np.mean([
                r["label"] for r in evaluation
            ]))
    }


def load_condition(populations, k, protocol, seed):

    lexical = natural.verify_arm(
        SPLITS, populations,
        k, protocol, seed
    )

    split, split_sha = (
        natural.load_verified_split(
            SPLITS, protocol, seed
        )
    )

    train, evaluation = natural.partition(
        populations[k], split
    )

    assert len(train) == 24895
    assert len(evaluation) == 6250

    assert lexical["split_sha256"] == split_sha

    assert all(
        r["fold_roles"][0] != "test"
        for r in train + evaluation
    )

    assert not {
        r["pair_id"] for r in train
    }.intersection(
        r["pair_id"] for r in evaluation
    )

    return train, evaluation, lexical


def prepare(root):

    populations = natural.load_all()

    theory = {}

    for k in natural.REUSE:

        result = expected_exposure(
            populations[k]
        )

        observed = []

        for seed in SEEDS:

            _, _, lexical = load_condition(
                populations, k, "pair", seed
            )

            observed.append(
                lexical["observed_exposure"][
                    "any_code_seen"
                ]
            )

        result["observed_split_rates"] = observed

        result["observed_mean"] = float(
            np.mean(observed)
        )

        result["observed_minus_expected"] = (
            result["observed_mean"]
            - result["expected_exact_code_exposure"]
        )

        theory[str(k)] = result

        print(
            f"k={k} "
            f"expected="
            f"{result['expected_exact_code_exposure']:.6f} "
            f"observed="
            f"{result['observed_mean']:.6f} "
            f"difference="
            f"{result['observed_minus_expected']:+.6f}",
            flush=True
        )

    pilot.save(
        root / "expected_exposure.json",
        {
            "sampling":
                "uniform_fixed_size_pair_split",
            "results": theory,
            "test_evaluated": False
        }
    )

    reports = []

    for k, protocol, seed in conditions():

        train, evaluation, lexical = load_condition(
            populations, k, protocol, seed
        )

        balance = partition_balance(
            train, evaluation
        )

        reports.append({
            "reuse_limit": k,
            "protocol": protocol,
            "split_seed": seed,
            "split_sha256":
                lexical["split_sha256"],
            "balance": balance,
            "observed_exposure":
                lexical["observed_exposure"]
        })

        print(
            f"k={k} {protocol:10s} "
            f"seed={seed:4d} "
            f"language_TV="
            f"{balance['language_total_variation']:.4f}",
            flush=True
        )

    assert len(reports) == 20

    pilot.save(
        root / "design_audit.json",
        reports
    )

    print("[PASS] Expected exposure calculated")
    print("[PASS] Twenty neural partition designs verified")
    print("[PASS] Language and class balance audited")
    print("[PASS] Reserved test pairs excluded")


def verify_completed(path, name, k, protocol, seed):

    report = pilot.load(
        path / "summary.json"
    )

    expected = {
        "model": name,
        "reuse_limit": k,
        "protocol": protocol,
        "split_seed": seed,
        "training_seed": TRAINING_SEED,
        "fixed_epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "training_pairs": 24895,
        "evaluation_pairs": 6250,
        "evaluation_used_for_selection": False,
        "test_evaluated": False
    }

    for field, value in expected.items():

        assert report[field] == value, field

    for filename, digest in report[
        "file_hashes"
    ].items():

        assert pilot.sha(
            path / filename
        ) == digest, filename

    history = pilot.load(
        path / "history.json"
    )

    assert [
        r["epoch"] for r in history
    ] == list(range(1, EPOCHS + 1))

    assert all(
        np.isfinite(r["training_loss"])
        for r in history
    )

    return report


def train_arm(
    root, name, k, protocol, split_seed,
    populations, x, c, lookup, roles, device
):

    started = time.perf_counter()

    train, evaluation, lexical = load_condition(
        populations, k, protocol, split_seed
    )

    # Cache roles refer to the original fold-0
    # development partition. These experiments
    # deliberately reassign development examples.

    for r in train + evaluation:

        for key in neural.keys(r):

            assert key in lookup

            assert roles[key] == (
                r["fold_roles"][0]
            )

    train_ids, train_y = neural.tensors(
        train, lookup, device
    )

    eval_ids, eval_y = neural.tensors(
        evaluation, lookup, device
    )

    pilot.seed_everything(TRAINING_SEED)

    model = neural.make_model(name).to(device)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    generator = torch.Generator()
    generator.manual_seed(TRAINING_SEED)

    output = output_path(
        root, name, k, protocol, split_seed
    )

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

        total_loss = 0.0
        count = 0

        for start in range(0, len(order), BATCH):

            idx = order[
                start:start+BATCH
            ].to(device)

            ids = train_ids[idx]
            y = train_y[idx]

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

            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            assert torch.isfinite(norm)

            optimizer.step()

            total_loss += float(
                loss.detach().item()
            ) * len(y)

            count += len(y)

        assert count == 24895

        history.append({
            "epoch": epoch,
            "training_loss":
                total_loss / count
        })

        print(
            f"{name} k={k} {protocol} "
            f"seed={split_seed} "
            f"epoch={epoch:02d} "
            f"loss={total_loss/count:.5f}",
            flush=True
        )

    # Evaluation happens only after fixed training.

    model.eval()

    metrics, probability, swap = pilot.evaluate(
        model, x, c,
        eval_ids, eval_y,
        check_swap=True
    )

    probability = np.asarray(
        probability, dtype=np.float64
    )

    assert probability.shape == (6250,)
    assert np.isfinite(probability).all()
    assert np.all(probability >= 0)
    assert np.all(probability <= 1)
    assert swap <= 1e-5

    y = eval_y.cpu().numpy().astype(int)

    computed = base.metrics(y, probability)

    for field in (
        "accuracy", "macro_f1", "roc_auc"
    ):

        assert abs(
            computed[field] - metrics[field]
        ) <= 1e-8

    metrics["tie_neutral_accuracy"] = (
        natural.tie_neutral_accuracy(
            y, probability
        )
    )

    pred_path = output / "predictions.jsonl"

    with pred_path.open(
        "w", encoding="utf-8"
    ) as f:

        for r, prob in zip(
            evaluation, probability
        ):

            record = {
                field: r[field]
                for field in (
                    "pair_id", "problem_id",
                    "component_id", "language",
                    "slot", "label"
                )
            }

            record.update({
                "probability_right_accepted":
                    float(prob),
                "role":
                    "development_evaluation"
            })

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
        "protocol": protocol,
        "split_seed": split_seed,
        "training_seed": TRAINING_SEED,
        "fixed_epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "trainable_parameters": parameter_count,
        "training_pairs": len(train),
        "evaluation_pairs": len(evaluation),
        "evaluation_used_for_selection": False,
        "split_sha256":
            lexical["split_sha256"],
        "arm_manifest_sha256":
            lexical["arm_manifest_sha256"],
        "observed_exposure":
            lexical["observed_exposure"],
        "balance":
            partition_balance(train, evaluation),
        "dataset_summary_sha256":
            pilot.sha(
                pilot.DATASET / "summary.json"
            ),
        "cache_summary_sha256":
            pilot.sha(
                pilot.CACHE / "summary.json"
            ),
        "training_script_sha256":
            pilot.sha(Path(__file__)),
        "model_script_sha256":
            pilot.sha(Path(pilot.__file__)),
        "cross_attention_script_sha256":
            pilot.sha(Path(neural.cross.__file__)),
        "metrics": metrics,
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

    verify_completed(
        output, name, k, protocol, split_seed
    )

    print(
        f"[PASS] {name} k={k} {protocol} "
        f"seed={split_seed} "
        f"F1={metrics['macro_f1']:.4f}",
        flush=True
    )

    del model, optimizer


def worker(root, name):

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = False

    populations = natural.load_all()

    x, c, lookup, roles = (
        neural.load_inventory(device)
    )

    for k, protocol, seed in conditions():

        path = output_path(
            root, name, k, protocol, seed
        )

        if (path / "summary.json").exists():

            verify_completed(
                path, name, k, protocol, seed
            )

            print(
                "[PASS] Existing verified run",
                path,
                flush=True
            )

            continue

        train_arm(
            root, name, k, protocol, seed,
            populations,
            x, c, lookup, roles, device
        )

    print(
        f"[PASS] All twenty {name} runs completed",
        flush=True
    )


def compare(root):

    populations = natural.load_all()

    reports = []

    for name in MODELS:

        for k, protocol, seed in conditions():

            _, evaluation, lexical = load_condition(
                populations, k, protocol, seed
            )

            path = output_path(
                root, name, k, protocol, seed
            )

            report = verify_completed(
                path, name, k, protocol, seed
            )

            assert report["split_sha256"] == (
                lexical["split_sha256"]
            )

            assert report["arm_manifest_sha256"] == (
                lexical["arm_manifest_sha256"]
            )

            assert report["observed_exposure"] == (
                lexical["observed_exposure"]
            )

            pred = list(pilot.rows(
                path / "predictions.jsonl"
            ))

            assert [
                identity(r) for r in pred
            ] == [
                identity(r) for r in evaluation
            ]

            y = np.asarray([
                r["label"] for r in pred
            ])

            p = np.asarray([
                r["probability_right_accepted"]
                for r in pred
            ])

            assert np.isfinite(p).all()
            assert np.all(p >= 0)
            assert np.all(p <= 1)

            observed = base.metrics(y, p)

            observed["tie_neutral_accuracy"] = (
                natural.tie_neutral_accuracy(y, p)
            )

            # Reconstruct missing diagnostic fields
            # from the saved evaluation probabilities.
            missing = set(observed) - set(report["metrics"])

            assert missing <= {"ties"}, missing

            if "ties" in missing:
                report["metrics"]["ties"] = int(
                    np.sum(p == 0.5)
                )
                report["ties_reconstructed_from_predictions"] = True

            for field, value in observed.items():

                assert abs(
                    value - report["metrics"][field]
                ) <= 1e-8, (name, k, protocol, seed, field)

            reports.append(report)

    assert len(reports) == 40

    summary = []

    for k in REUSE:

        print(f"\n===== REUSE LIMIT {k} =====")

        for name in MODELS:

            protocols = {}

            for protocol in PROTOCOLS:

                selected = [
                    r for r in reports
                    if r["reuse_limit"] == k
                    and r["protocol"] == protocol
                    and r["model"] == name
                ]

                assert len(selected) == 5

                assert [
                    r["split_seed"]
                    for r in selected
                ] == list(SEEDS)

                protocols[protocol] = {
                    field: natural.describe([
                        r["metrics"][field]
                        for r in selected
                    ])
                    for field in (
                        "macro_f1",
                        "accuracy",
                        "roc_auc"
                    )
                }

            a = protocols["pair"]["macro_f1"]
            b = protocols["component"]["macro_f1"]

            differences = np.asarray(
                a["values"]
            ) - np.asarray(
                b["values"]
            )

            effect = natural.describe(
                differences
            )

            summary.append({
                "model": name,
                "reuse_limit": k,
                "protocols": protocols,
                "pair_minus_component":
                    effect,
                "comparison_type":
                    "descriptive_seed_indexed_difference"
            })

            print(
                f"{name:8s} "
                f"pair={a['mean']:.4f}"
                f"+/-{a['sample_sd']:.4f} "
                f"component={b['mean']:.4f}"
                f"+/-{b['sample_sd']:.4f} "
                f"delta={effect['mean']:+.4f}",
                flush=True
            )

    for name in MODELS:

        low = next(
            r for r in summary
            if r["model"] == name
            and r["reuse_limit"] == 1
        )

        high = next(
            r for r in summary
            if r["model"] == name
            and r["reuse_limit"] == 5
        )

        interaction = (
            high["pair_minus_component"]["mean"]
            - low["pair_minus_component"]["mean"]
        )

        print(
            f"{name}: descriptive reuse-by-split "
            f"interaction={interaction:+.4f}"
        )

    pilot.save(
        root / "comparison.json",
        {
            "purpose":
                "natural_split_neural_replication",
            "split_seeds": list(SEEDS),
            "training_seed": TRAINING_SEED,
            "fixed_epochs": EPOCHS,
            "training_runs": 40,
            "results": summary,
            "individual_conditions": reports,
            "expected_exposure":
                pilot.load(
                    root / "expected_exposure.json"
                ),
            "uncertainty":
                "descriptive_variation_across_splits",
            "test_evaluated": False
        }
    )

    print("[PASS] All forty neural runs verified")
    print("[PASS] Exact lexical/neural partition alignment")
    print("[PASS] Prediction metrics independently reconciled")
    print("[PASS] Four hundred epoch observations retained")
    print("[PASS] No evaluation-based checkpoint selection")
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
        choices=MODELS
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
