"""Matched graph-connectivity and training-exposure experiments."""
import os as _pairwise_os

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_pairwise_pilot as pilot
import train_structural_pilot as graph
import controlled_leakage_pilot as leakage
import neural_leakage_pilot as neural


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

NEURAL = (
    AUDIT / "neural_leakage_pilot_20261205_201823"
)

REUSE = (1, 2, 3, 5)
RATES = (0, 25, 50, 75, 100)

EPOCHS = 10
SEED = 42
BATCH = 64
LR = 3e-4
WEIGHT_DECAY = 1e-4


def conditions():

    return [
        (name, k, rate)
        for k in REUSE
        for name, rates in (
            ("G-AST", RATES),
            ("G-Seq", (0, 100))
        )
        for rate in rates
    ]


def arm_path(root, name, k, rate):

    return (
        root / name / f"k{k}_exposure{rate}"
    )


def verify_files(root, summary):

    for filename, expected in summary[
        "file_hashes"
    ].items():

        assert pilot.sha(
            root / filename
        ) == expected, filename


def record_identity(r):

    return (
        r["pair_id"],
        r["label"],
        r["problem_id"],
        r["component_id"],
        r["language"]
    )


def make_tensors(records, store, device, donors=None):

    indices = []
    labels = []

    for r in records:

        expected_role = (
            "validation"
            if donors is None or r["pair_id"] in donors
            else "train"
        )

        assert r["fold_roles"][0] == expected_role

        row = []

        for side in ("left", "right"):

            key = "code:" + r[side + "_sha256"]

            idx = store.lookup[key]

            d = store.docs[idx]

            assert d["role"] == expected_role
            assert d["language"] == r["language"]

            assert d["content_tokens"] + 2 == (
                r[side + "_tokens"]
            )

            row.append(idx)

        indices.append(row)
        labels.append(r["label"])

    return (
        torch.tensor(
            indices,
            dtype=torch.long,
            device=device
        ),
        torch.tensor(
            labels,
            dtype=torch.float32,
            device=device
        )
    )


@torch.inference_mode()
def evaluate(model, store, ids, labels):

    model.eval()

    probabilities = []
    total_loss = 0.0
    swap_error = 0.0

    for start in range(0, len(labels), BATCH):

        x = ids[start:start+BATCH]

        y = labels[start:start+BATCH]

        logits = graph.forward_indices(
            model, store, None, x
        )

        reversed_logits = graph.forward_indices(
            model, store, None, x, swap=True
        )

        p = torch.sigmoid(logits)

        q = torch.sigmoid(reversed_logits)

        error = float(
            (p + q - 1).abs().max().item()
        )

        swap_error = max(swap_error, error)

        total_loss += float(
            nn.functional
            .binary_cross_entropy_with_logits(
                logits, y, reduction="sum"
            ).item()
        )

        probabilities.extend(
            p.cpu().numpy().tolist()
        )

    probability = np.asarray(
        probabilities, dtype=np.float64
    )

    assert np.isfinite(probability).all()
    assert np.all(probability >= 0)
    assert np.all(probability <= 1)
    assert swap_error <= 1e-5

    result = leakage.metrics(
        labels.cpu().numpy().astype(int),
        probability
    )

    result["loss"] = total_loss / len(labels)

    return result, probability, swap_error


def verify_completed(root, name, k, rate):

    report = pilot.load(root / "summary.json")

    assert report["model"] == name
    assert report["reuse_limit"] == k
    assert report["exposure_percentage"] == rate

    assert report["fixed_epochs"] == EPOCHS
    assert report["training_seed"] == SEED
    assert report["batch_size"] == BATCH
    assert report["learning_rate"] == LR
    assert report["weight_decay"] == WEIGHT_DECAY

    assert report["trainable_parameters"] == 157954

    assert report["training_pairs"] == 24895
    assert report["evaluation_pairs"] == 1250

    assert report["evaluation_used_for_selection"] is False
    assert report["test_evaluated"] is False

    assert report["graph_cache_sha256"] == pilot.sha(
        graph.GRAPH / "summary.json"
    )

    _, _, _, arm = neural.load_arm(k, rate)

    assert report["arm_manifest_sha256"] == (
        arm["arm_manifest_sha256"]
    )

    verify_files(root, report)

    history = pilot.load(root / "history.json")

    assert len(history) == EPOCHS

    assert [r["epoch"] for r in history] == (
        list(range(1, EPOCHS + 1))
    )

    assert all(
        np.isfinite(r["training_loss"])
        for r in history
    )

    return report


def train_arm(root, name, k, rate, store, device):

    started = time.perf_counter()

    train, targets, manifest, arm = neural.load_arm(
        k, rate
    )

    donors = set(manifest["donor_pair_ids"])

    assert len(train) == 24895
    assert len(targets) == 1250

    assert not {
        r["pair_id"] for r in train
    }.intersection(
        r["pair_id"] for r in targets
    )

    train_ids, train_y = make_tensors(
        train, store, device, donors
    )

    target_ids, target_y = make_tensors(
        targets, store, device
    )

    pilot.seed_everything(SEED)

    model = graph.StructuralModel(
        *graph.MODES[name]
    ).to(device)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    assert parameters == 157954

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    output = arm_path(root, name, k, rate)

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

        for start in range(0, len(order), BATCH):

            index = order[
                start:start+BATCH
            ].to(device)

            ids = train_ids[index]
            y = train_y[index]

            optimizer.zero_grad(set_to_none=True)

            logits = graph.forward_indices(
                model, store, None, ids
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

            total += float(
                loss.detach().item()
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
            f"loss={total/count:.5f}",
            flush=True
        )

    # No target predictions or target metrics
    # were computed during training.

    result, prob, swap = evaluate(
        model, store,
        target_ids, target_y
    )

    assert len(prob) == 1250

    with (output / "predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for r, p in zip(targets, prob):

            record = {
                "pair_id": r["pair_id"],
                "problem_id": r["problem_id"],
                "component_id": r["component_id"],
                "language": r["language"],
                "label": r["label"],
                "role": "development_evaluation",
                "probability_right_accepted":
                    float(p)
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
        "aggregation": graph.MODES[name][0],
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
        "arm_manifest_sha256":
            arm["arm_manifest_sha256"],
        "observed_exposure":
            arm["observed_exposure"],
        "graph_cache_sha256":
            pilot.sha(graph.GRAPH / "summary.json"),
        "dataset_summary_sha256":
            pilot.sha(pilot.DATASET / "summary.json"),
        "architecture_script_sha256":
            pilot.sha(Path(graph.__file__)),
        "training_script_sha256":
            pilot.sha(Path(__file__)),
        "metrics": result,
        "maximum_swap_probability_error": swap,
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
        f"[PASS] {name} k={k} exposure={rate}% "
        f"F1={result['macro_f1']:.4f}",
        flush=True
    )

    del model, optimizer


def worker(root, worker_id):

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = False

    store = graph.GraphStore(
        graph.GRAPH, device
    )

    assigned = conditions()[worker_id::2]

    assert len(assigned) == 14

    print(
        f"[PASS] Worker {worker_id}: "
        f"{len(assigned)} assigned arms"
    )

    for name, k, rate in assigned:

        output = arm_path(
            root, name, k, rate
        )

        if (output / "summary.json").exists():

            verify_completed(
                output, name, k, rate
            )

            print("[PASS] Existing verified arm", output)

            continue

        train_arm(
            root, name, k, rate,
            store, device
        )

    print(
        "[PASS] Worker completed",
        worker_id
    )


def aligned_probabilities(path, targets, field):

    pred = list(pilot.rows(path))

    assert len(pred) == len(targets)

    assert [
        record_identity(r) for r in pred
    ] == [
        record_identity(r) for r in targets
    ]

    p = np.asarray([
        r[field] for r in pred
    ], dtype=np.float64)

    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.all(p <= 1)

    return p


def compare(root):

    results = []
    interactions = []

    for k in REUSE:

        probabilities = {}
        observed_metrics = {}
        reference = None

        for rate in RATES:

            _, targets, _, arm = neural.load_arm(
                k, rate
            )

            identity = [
                record_identity(r)
                for r in targets
            ]

            if reference is None:

                reference = identity

            assert identity == reference

            y = np.asarray([
                r["label"] for r in targets
            ])

            components = [
                r["component_id"] for r in targets
            ]

            # Existing lexical and entity predictions.

            lexical_path = (
                neural.ARMS
                / f"k{k}_exposure{rate}"
                / "predictions.jsonl"
            )

            assert pilot.sha(lexical_path) == (
                arm["prediction_sha256"]
            )

            for name, field in (
                ("TFIDF", "tfidf_probability"),
                ("Entity", "entity_probability")
            ):

                probabilities[(name, rate)] = (
                    aligned_probabilities(
                        lexical_path, targets, field
                    )
                )

            # Existing neural predictions.

            for name in ("M1", "XTrue"):

                path = arm_path(
                    NEURAL, name, k, rate
                )

                report = pilot.load(
                    path / "summary.json"
                )

                verify_files(path, report)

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

                probabilities[(name, rate)] = (
                    aligned_probabilities(
                        path / "predictions.jsonl",
                        targets,
                        "probability_right_accepted"
                    )
                )

            # New graph conditions.

            names = ["G-AST"]

            if rate in (0, 100):

                names.append("G-Seq")

            for name in names:

                path = arm_path(
                    root, name, k, rate
                )

                report = verify_completed(
                    path, name, k, rate
                )

                p = aligned_probabilities(
                    path / "predictions.jsonl",
                    targets,
                    "probability_right_accepted"
                )

                observed = leakage.metrics(y, p)

                for field in (
                    "accuracy", "macro_f1", "roc_auc"
                ):

                    assert abs(
                        observed[field]
                        - report["metrics"][field]
                    ) <= 1e-8

                probabilities[(name, rate)] = p

        observed_metrics = {
            key: leakage.metrics(y, p)
            for key, p in probabilities.items()
        }

        samples, n_components = (
            neural.component_bootstrap(
                y, probabilities, components
            )
        )

        print(f"\n===== REUSE LIMIT {k} =====")

        for (name, rate), m in observed_metrics.items():

            baseline = observed_metrics[
                (name, 0)
            ]["macro_f1"]

            delta = m["macro_f1"] - baseline

            lo, hi = np.quantile(
                samples[(name, rate)]
                - samples[(name, 0)],
                [0.025, 0.975]
            )

            record = {
                "model": name,
                "reuse_limit": k,
                "exposure_percentage": rate,
                "evaluation_pairs": len(y),
                "evaluation_components": n_components,
                **m,
                "delta_from_zero_exposure": float(delta),
                "paired_delta_interval": [
                    float(lo), float(hi)
                ]
            }

            results.append(record)

            if name in ("G-AST", "G-Seq"):

                print(
                    f"{name:8s} exposure={rate:3d}% "
                    f"F1={m['macro_f1']:.4f} "
                    f"delta={delta:+.4f} "
                    f"CI=[{lo:+.4f},{hi:+.4f}]"
                )

        def endpoint_change(name):

            return (
                observed_metrics[(name, 100)]["macro_f1"]
                - observed_metrics[(name, 0)]["macro_f1"]
            )

        ast_change = endpoint_change("G-AST")
        seq_change = endpoint_change("G-Seq")

        interaction = ast_change - seq_change

        distribution = (
            samples[("G-AST", 100)]
            - samples[("G-AST", 0)]
            - samples[("G-Seq", 100)]
            + samples[("G-Seq", 0)]
        )

        lo, hi = np.quantile(
            distribution, [0.025, 0.975]
        )

        interactions.append({
            "reuse_limit": k,
            "ast_exposure_effect": float(ast_change),
            "sequential_exposure_effect": float(seq_change),
            "exposure_connectivity_interaction":
                float(interaction),
            "paired_95_percent_interval": [
                float(lo), float(hi)
            ]
        })

        print(
            f"AST-by-exposure interaction: "
            f"{interaction:+.4f} "
            f"CI=[{lo:+.4f},{hi:+.4f}]"
        )

    assert len(results) == 108
    assert len(interactions) == 4

    assert sum(
        r["model"] in ("G-AST", "G-Seq")
        for r in results
    ) == 28

    pilot.save(
        root / "comparison.json",
        {
            "purpose":
                "exploratory_graph_exposure_interaction",
            "training_seed": SEED,
            "fixed_training_epochs": EPOCHS,
            "graph_batch_size": BATCH,
            "graph_trainable_parameters": 157954,
            "graph_conditions": 28,
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 2026,
            "bootstrap_unit": "connected_component",
            "results": results,
            "paired_interactions": interactions,
            "test_evaluated": False
        }
    )

    print("[PASS] All 28 graph arms verified")
    print("[PASS] All 108 model-condition results reconciled")
    print("[PASS] Fixed evaluation targets")
    print("[PASS] Matched graph parameters")
    print("[PASS] Four paired interaction contrasts")
    print("[PASS] No target-based checkpoint selection")
    print("[PASS] No held-out test evaluation")
    print("Output:", root)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--worker",
        type=int,
        choices=(0, 1)
    )

    p.add_argument(
        "--output",
        required=True,
        type=Path
    )

    p.add_argument(
        "--compare",
        action="store_true"
    )

    a = p.parse_args()

    if a.compare:

        compare(a.output)

    else:

        assert a.worker is not None

        worker(a.output, a.worker)
