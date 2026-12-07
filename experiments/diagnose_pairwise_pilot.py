"""Paired development diagnostics for frozen-encoder models."""
import os as _pairwise_os

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import train_pairwise_pilot as pilot


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

RUN = AUDIT / "neural_comparison_pilot_20261204_165132"

TFIDF = AUDIT / "tfidf_baseline_pilot_20261204_155654"

BOOTSTRAP_SEED = 2026
BOOTSTRAP_REPLICATES = 2000


def length_band(n):

    if n <= 512:
        return "short"

    if n <= 2048:
        return "medium"

    return "long"


def component_derangement(ids, components):

    groups = defaultdict(list)

    for i in ids:
        groups[components[i]].append(i)

    largest = max(map(len, groups.values()))

    if 2 * largest > len(ids):
        return None

    ordered = [
        i for group in sorted(groups)
        for i in sorted(groups[group])
    ]

    rotated = (
        ordered[largest:] + ordered[:largest]
    )

    mapping = dict(zip(ordered, rotated))

    assert set(mapping) == set(mapping.values())

    assert all(
        components[a] != components[b]
        for a, b in mapping.items()
    )

    return mapping


def make_specification_control(ids, records, counts):

    original = ids[:, 2].cpu().numpy()

    components = {}

    for i, r in zip(original, records):

        i = int(i)

        assert components.setdefault(
            i, r["component_id"]
        ) == r["component_id"]

    unique = sorted(components)

    selected = torch.tensor(
        unique, device=counts.device
    )

    lengths = dict(zip(
        unique,
        counts[selected].sum(dim=1).cpu().tolist()
    ))

    bands = defaultdict(list)

    for i in unique:
        bands[length_band(lengths[i] + 2)].append(i)

    mapping = {}
    strategy = "within_length_band"

    for band, members in sorted(bands.items()):

        m = component_derangement(
            members, components
        )

        if m is None:

            strategy = "global_component_derangement"

            mapping = component_derangement(
                unique, components
            )

            assert mapping is not None
            break

        mapping.update(m)

    assert set(mapping) == set(unique)

    replacement = np.asarray([
        mapping[int(i)] for i in original
    ])

    assert np.all(original != replacement)

    assert all(
        components[int(a)] != components[int(b)]
        for a, b in zip(original, replacement)
    )

    modified = ids.clone()

    modified[:, 2] = torch.as_tensor(
        replacement,
        dtype=torch.long,
        device=ids.device
    )

    assert torch.equal(
        modified[:, :2], ids[:, :2]
    )

    same_band = np.mean([
        length_band(lengths[int(a)] + 2)
        == length_band(lengths[int(b)] + 2)
        for a, b in zip(original, replacement)
    ])

    report = {
        "strategy": strategy,
        "unique_specifications": len(unique),
        "replaced_pairs": len(original),
        "same_length_band_fraction": float(same_band),
        "median_absolute_log_length_ratio": float(
            np.median([
                abs(np.log(
                    (lengths[int(b)] + 1)
                    / (lengths[int(a)] + 1)
                ))
                for a, b in zip(original, replacement)
            ])
        ),
        "different_component_for_every_pair": True,
        "codes_unchanged": True,
        "replacement_role": "validation"
    }

    return modified, report


def macro_f1_from_counts(cm):

    tn, fp, fn, tp = np.moveaxis(cm, -1, 0)

    f0 = 2 * tn / np.maximum(
        2 * tn + fp + fn, 1
    )

    f1 = 2 * tp / np.maximum(
        2 * tp + fp + fn, 1
    )

    return (f0 + f1) / 2


def bootstrap(y, predictions, components):

    groups = sorted(set(components))

    lookup = {
        g: i for i, g in enumerate(groups)
    }

    index = np.asarray([
        lookup[g] for g in components
    ])

    tables = {}

    for name, prob in predictions.items():

        pred = (prob > 0.5).astype(int)

        cm = np.zeros(
            (len(groups), 4), dtype=np.int64
        )

        np.add.at(
            cm, (index, 2 * y + pred), 1
        )

        assert cm.sum() == len(y)

        tables[name] = cm

    rng = np.random.default_rng(
        BOOTSTRAP_SEED
    )

    samples = defaultdict(list)

    for start in range(
        0, BOOTSTRAP_REPLICATES, 100
    ):

        n = min(
            100, BOOTSTRAP_REPLICATES - start
        )

        weights = rng.multinomial(
            len(groups),
            np.full(
                len(groups), 1.0 / len(groups)
            ),
            size=n
        )

        for name, cm in tables.items():

            scores = macro_f1_from_counts(
                weights @ cm
            )

            samples[name].extend(scores.tolist())

    return {
        name: np.asarray(v)
        for name, v in samples.items()
    }, len(groups)


def read_predictions(root, records):

    summary = pilot.load(root / "summary.json")

    assert summary["test_evaluated"] is False

    assert summary["dataset_sha256"] == pilot.sha(
        pilot.DATASET / "pairs_k1.jsonl"
    )

    path = root / "validation_predictions.jsonl"

    assert pilot.sha(path) == summary[
        "file_hashes"
    ][path.name]

    predictions = list(pilot.rows(path))

    lookup = {
        r["pair_id"]: r for r in predictions
    }

    assert len(predictions) == len(lookup) == len(records)

    assert set(lookup) == {
        r["pair_id"] for r in records
    }

    prob = []

    for r in records:

        p = lookup[r["pair_id"]]

        assert p["role"] == "validation"

        for key in (
            "label", "language", "component_id"
        ):
            assert p[key] == r[key]

        value = p["probability_right_accepted"]

        assert 0 <= value <= 1

        assert p["prediction"] == int(value > 0.5)

        prob.append(value)

    return np.asarray(prob), summary


def self_test():

    mapping = component_derangement(
        [0, 1, 2, 3],
        {0: "a", 1: "a", 2: "b", 3: "c"}
    )

    assert mapping is not None

    assert component_derangement(
        [0, 1, 2],
        {0: "a", 1: "a", 2: "b"}
    ) is None

    assert macro_f1_from_counts(
        np.array([10, 0, 0, 10])
    ) == 1.0

    assert np.isclose(
        macro_f1_from_counts(
            np.array([10, 10, 0, 0])
        ),
        1 / 3
    )

    print("[PASS] Component derangement tests")
    print("[PASS] Macro-F1 calculation tests")


def run(output):

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = False

    pilot.seed_everything(pilot.SEED)

    x, c, arrays, records = pilot.load_data(device)

    val_ids, val_y = arrays["validation"]

    records = records["validation"]

    y = val_y.cpu().numpy().astype(int)

    assert len(y) == 6250

    predictions = {}
    summaries = {}

    for name, root in [
        ("TFIDF", TFIDF),
        *[(m, RUN / m) for m in pilot.CONFIGS]
    ]:

        predictions[name], summaries[name] = \
            read_predictions(root, records)

        actual = pilot.metrics(
            y, predictions[name]
        )

        assert abs(
            actual["macro_f1"]
            - summaries[name]["validation_macro_f1"]
        ) < 1e-8

    print("[PASS] All six saved prediction sets reconciled")

    modified, substitution = \
        make_specification_control(
            val_ids, records, c
        )

    effects = {}

    for name in ("M4", "M5"):

        model = pilot.PairwiseModel(
            *pilot.CONFIGS[name]
        ).to(device)

        root = RUN / name

        checkpoint = root / "best_model.pt"

        assert pilot.sha(checkpoint) == summaries[
            name
        ]["file_hashes"][checkpoint.name]

        state = torch.load(
            checkpoint,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(state)
        model.eval()

        _, original, _ = pilot.evaluate(
            model, x, c, val_ids, val_y
        )

        replay_error = float(np.max(
            np.abs(original - predictions[name])
        ))

        assert replay_error <= 1e-5

        _, replaced, swap_error = pilot.evaluate(
            model, x, c, modified, val_y,
            check_swap=True
        )

        assert swap_error <= 1e-5

        predictions[name + "_mismatched"] = replaced

        change = np.abs(original - replaced)

        effects[name] = {
            "original": pilot.metrics(y, original),
            "mismatched": pilot.metrics(y, replaced),
            "checkpoint_replay_max_error": replay_error,
            "mean_absolute_probability_change":
                float(change.mean()),
            "median_absolute_probability_change":
                float(np.median(change)),
            "prediction_flip_fraction": float(np.mean(
                (original > 0.5)
                != (replaced > 0.5)
            )),
            "maximum_swap_probability_error":
                swap_error
        }

        print(
            f"[PASS] {name}: specification substitution",
            flush=True
        )

        del model, state

    components = [
        r["component_id"] for r in records
    ]

    samples, component_count = bootstrap(
        y, predictions, components
    )

    contrasts = [
        ("M1", "TFIDF"),
        ("M2", "M1"),
        ("M3", "M2"),
        ("M4", "M2"),
        ("M5", "M3"),
        ("M5", "TFIDF"),
        ("M4", "M4_mismatched"),
        ("M5", "M5_mismatched")
    ]

    observed = {
        name: pilot.metrics(y, prob)
        for name, prob in predictions.items()
    }

    differences = {}

    for a, b in contrasts:

        delta = samples[a] - samples[b]

        low, high = np.quantile(
            delta, [0.025, 0.975]
        )

        differences[a + "_minus_" + b] = {
            "macro_f1_difference":
                observed[a]["macro_f1"]
                - observed[b]["macro_f1"],
            "bootstrap_95_percent_interval": [
                float(low), float(high)
            ]
        }

    short = np.asarray([
        max(
            r["left_tokens"],
            r["right_tokens"]
        ) <= 512
        for r in records
    ])

    subgroups = {}

    for name, mask in (
        ("both_programs_at_most_512", short),
        ("at_least_one_program_over_512", ~short)
    ):

        assert mask.any()

        subgroups[name] = {
            "pairs": int(mask.sum()),
            "components": len({
                components[i]
                for i in np.flatnonzero(mask)
            }),
            "models": {
                model: pilot.metrics(
                    y[mask], prob[mask]
                )
                for model, prob in predictions.items()
            }
        }

    output.mkdir(parents=True, exist_ok=False)

    path = output / "matched_predictions.jsonl"

    with path.open("w", encoding="utf-8") as f:

        for i, r in enumerate(records):

            f.write(json.dumps({
                "pair_id": r["pair_id"],
                "problem_id": r["problem_id"],
                "component_id": r["component_id"],
                "language": r["language"],
                "label": int(y[i]),
                "both_programs_at_most_512":
                    bool(short[i]),
                "original_specification_index":
                    int(val_ids[i, 2].item()),
                "replacement_specification_index":
                    int(modified[i, 2].item()),
                "probabilities": {
                    name: float(prob[i])
                    for name, prob in predictions.items()
                },
                "role": "validation"
            }, sort_keys=True) + "\n")

    report = {
        "purpose": "exploratory_development_diagnostics",
        "fold": 0,
        "reuse_limit": 1,
        "training_seed": 42,
        "validation_pairs": len(y),
        "validation_components": component_count,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_unit": "connected_component",
        "checkpoint_retrained": False,
        "test_evaluated": False,
        "model_metrics": observed,
        "paired_contrasts": differences,
        "length_subgroups": subgroups,
        "specification_substitution": substitution,
        "specification_effects": effects,
        "predictions_sha256": pilot.sha(path)
    }

    pilot.save(output / "summary.json", report)

    print("\n===== PAIRED MACRO-F1 CONTRASTS =====")

    for name, r in differences.items():

        lo, hi = r[
            "bootstrap_95_percent_interval"
        ]

        print(
            f"{name:28s} "
            f"delta={r['macro_f1_difference']:+.4f} "
            f"interval=[{lo:+.4f}, {hi:+.4f}]"
        )

    print("\n===== SPECIFICATION UTILIZATION =====")

    print(json.dumps({
        "substitution": substitution,
        "effects": effects
    }, indent=2))

    print("\n===== LENGTH SUBGROUPS =====")

    for group, r in subgroups.items():

        print(group, "pairs:", r["pairs"])

        for name, scores in r["models"].items():

            print(
                name,
                "Macro-F1:",
                round(scores["macro_f1"], 4)
            )

    print("[PASS] Paired prediction alignment")
    print("[PASS] Component-level bootstrap completed")
    print("[PASS] Existing checkpoints unchanged")
    print("[PASS] Held-out test not evaluated")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")

    args = p.parse_args()

    self_test()

    if not args.self_test:

        assert args.output is not None
        run(args.output)
