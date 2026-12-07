"""Matched cross-attention specification-control pilot."""
import os as _pairwise_os

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_pairwise_pilot as pilot
import diagnose_pairwise_pilot as diag


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

DIAGNOSTICS = (
    AUDIT / "pairwise_diagnostics_20261205_000146"
)

VARIANTS = {
    "XTrue": ("cross_attention", True),
    "XPerm": ("cross_attention", True)
}


class CrossAttentionModel(nn.Module):

    def __init__(self, aggregation, specification):

        super().__init__()

        assert aggregation == "cross_attention"
        assert specification

        self.aggregation = aggregation
        self.specification = specification

        h = pilot.HIDDEN

        self.projection = nn.Sequential(
            nn.Linear(pilot.DIM, h),
            nn.LayerNorm(h),
            nn.GELU()
        )

        self.positions = nn.Parameter(
            torch.zeros(1, pilot.MAX_WINDOWS, h)
        )

        nn.init.normal_(self.positions, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=h,
            nhead=4,
            dim_feedforward=256,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.hierarchy = nn.TransformerEncoder(
            layer,
            num_layers=1,
            enable_nested_tensor=False
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=h,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )

        self.cross_norm = nn.LayerNorm(h)
        self.cross_dropout = nn.Dropout(0.1)

        self.scorer = nn.Sequential(
            nn.Linear(4 * h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(h, 1)
        )

    def encode(self, x, counts):

        assert x.ndim == 3

        h = self.projection(x)
        h = h + self.positions[:, :x.shape[1]]

        return self.hierarchy(
            h,
            src_key_padding_mask=(counts == 0)
        )

    @staticmethod
    def pool(h, counts):

        weights = counts.unsqueeze(-1).float()

        return (
            (h * weights).sum(dim=1)
            / weights.sum(dim=1)
        )

    def score(self, code, counts, spec, sc, hs):

        attended, _ = self.cross_attention(
            query=code,
            key=spec,
            value=spec,
            key_padding_mask=(sc == 0),
            need_weights=False
        )

        conditioned = self.cross_norm(
            code + self.cross_dropout(attended)
        )

        hc = self.pool(conditioned, counts)

        features = torch.cat([
            hc,
            hs,
            hc * hs,
            torch.abs(hc - hs)
        ], dim=-1)

        return self.scorer(features).squeeze(-1)

    def forward(self, a, ac, b, bc, s=None, sc=None):

        assert s is not None and sc is not None

        ha = self.encode(a, ac)
        hb = self.encode(b, bc)
        hs = self.encode(s, sc)

        pooled_spec = self.pool(hs, sc)

        qa = self.score(
            ha, ac, hs, sc, pooled_spec
        )

        qb = self.score(
            hb, bc, hs, sc, pooled_spec
        )

        return qb - qa


def configure():

    # Process-local overrides only.
    # Existing M1-M5 source files remain unchanged.

    pilot.CONFIGS = VARIANTS.copy()
    pilot.PairwiseModel = CrossAttentionModel


def self_test():

    configure()

    pilot.self_test()

    pilot.seed_everything(pilot.SEED)

    model = CrossAttentionModel(
        "cross_attention", True
    ).eval()

    a = torch.randn(2, 3, pilot.DIM)
    b = torch.randn(2, 3, pilot.DIM)
    s = torch.randn(2, 3, pilot.DIM)

    counts = torch.tensor([
        [510, 20, 0],
        [250, 0, 0]
    ])

    with torch.no_grad():

        original = model(
            a, counts, b, counts, s, counts
        )

        modified = s.clone()
        modified[counts == 0] = 10000

        padded = model(
            a, counts, b, counts,
            modified, counts
        )

        assert torch.allclose(
            original, padded,
            atol=1e-5, rtol=0
        )

    print("[PASS] Specification padding isolation")


def permutation(ids, records, counts, role):

    modified, report = (
        diag.make_specification_control(
            ids, records, counts
        )
    )

    report["replacement_role"] = role

    original = ids[:, 2].cpu().tolist()
    replaced = modified[:, 2].cpu().tolist()

    mapping = {}

    for a, b in zip(original, replaced):

        assert a != b
        assert mapping.setdefault(a, b) == b

    assert set(mapping) == set(mapping.values())

    assert torch.equal(
        ids[:, :2], modified[:, :2]
    )

    return modified, report, sorted(mapping.items())


def verify_validation_permutation(ids, modified, records):

    summary = pilot.load(
        DIAGNOSTICS / "summary.json"
    )

    path = (
        DIAGNOSTICS / "matched_predictions.jsonl"
    )

    assert pilot.sha(path) == (
        summary["predictions_sha256"]
    )

    reference = {
        r["pair_id"]: r
        for r in pilot.rows(path)
    }

    assert len(reference) == len(records) == 6250

    original = ids[:, 2].cpu().tolist()
    replaced = modified[:, 2].cpu().tolist()

    for i, r in enumerate(records):

        saved = reference[r["pair_id"]]

        assert saved["label"] == r["label"]

        assert saved[
            "original_specification_index"
        ] == original[i]

        assert saved[
            "replacement_specification_index"
        ] == replaced[i]

    print("[PASS] Previous validation intervention reproduced")


def run(name, output):

    configure()

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = False

    x, c, arrays, records = pilot.load_data(device)

    train_ids, train_y = arrays["train"]
    val_ids, val_y = arrays["validation"]

    perm_train, train_report, train_map = permutation(
        train_ids, records["train"], c, "train"
    )

    perm_val, val_report, val_map = permutation(
        val_ids, records["validation"], c,
        "validation"
    )

    verify_validation_permutation(
        val_ids, perm_val,
        records["validation"]
    )

    root = output / name

    plan = {
        "variant": name,
        "training_specification": (
            "correct" if name == "XTrue"
            else "permuted"
        ),
        "training_permutation": train_report,
        "validation_permutation": val_report,
        "training_mapping": train_map,
        "validation_mapping": val_map,
        "checkpoint_selection_inputs":
            "correct_validation_specification",
        "seed": pilot.SEED,
        "dataset_summary_sha256": pilot.sha(
            pilot.DATASET / "summary.json"
        ),
        "cache_summary_sha256": pilot.sha(
            pilot.CACHE / "summary.json"
        ),
        "cross_attention_script_sha256":
            pilot.sha(Path(__file__)),
        "base_training_script_sha256":
            pilot.sha(Path(pilot.__file__)),
        "diagnostic_script_sha256":
            pilot.sha(Path(diag.__file__)),
        "test_evaluated": False
    }

    pilot.save(
        output / f"{name}_plan.json",
        plan
    )

    modified_arrays = dict(arrays)

    if name == "XPerm":

        modified_arrays["train"] = (
            perm_train, train_y
        )

    pilot.train(
        name,
        output,
        device,
        (x, c, modified_arrays, records)
    )

    # Restore the selected checkpoint and evaluate
    # both correct and mismatched specification inputs.

    summary = pilot.load(root / "summary.json")

    checkpoint = root / "best_model.pt"

    assert pilot.sha(checkpoint) == (
        summary["file_hashes"][checkpoint.name]
    )

    model = CrossAttentionModel(
        *VARIANTS[name]
    ).to(device)

    model.load_state_dict(torch.load(
        checkpoint,
        map_location=device,
        weights_only=True
    ))

    original_metrics, original, swap1 = pilot.evaluate(
        model, x, c, val_ids, val_y,
        check_swap=True
    )

    mismatch_metrics, mismatch, swap2 = pilot.evaluate(
        model, x, c, perm_val, val_y,
        check_swap=True
    )

    saved, _ = diag.read_predictions(
        root, records["validation"]
    )

    replay_error = float(np.max(
        np.abs(original - saved)
    ))

    assert replay_error <= 1e-5
    assert max(swap1, swap2) <= 1e-5

    path = output / f"{name}_intervention.jsonl"

    with path.open("w", encoding="utf-8") as f:

        for i, r in enumerate(
            records["validation"]
        ):

            f.write(json.dumps({
                "pair_id": r["pair_id"],
                "component_id": r["component_id"],
                "language": r["language"],
                "label": r["label"],
                "correct_specification_probability":
                    float(original[i]),
                "permuted_specification_probability":
                    float(mismatch[i]),
                "role": "validation"
            }, sort_keys=True) + "\n")

    report = {
        "variant": name,
        "correct": original_metrics,
        "permuted": mismatch_metrics,
        "mean_absolute_probability_change":
            float(np.abs(original - mismatch).mean()),
        "prediction_flip_fraction":
            float(np.mean(
                (original > 0.5) != (mismatch > 0.5)
            )),
        "checkpoint_replay_max_error": replay_error,
        "maximum_swap_probability_error":
            max(swap1, swap2),
        "trainable_parameters":
            summary["trainable_parameters"],
        "predictions_sha256": pilot.sha(path),
        "plan_sha256": pilot.sha(
            output / f"{name}_plan.json"
        ),
        "test_evaluated": False
    }

    pilot.save(
        output / f"{name}_intervention_summary.json",
        report
    )

    print(json.dumps(report, indent=2))

    print(
        f"[PASS] {name}: "
        "both specification conditions evaluated"
    )


def validate(output):

    records = [
        r for r in pilot.rows(
            pilot.DATASET / "pairs_k1.jsonl"
        )
        if r["fold_roles"][0] == "validation"
    ]

    assert len(records) == 6250

    y = np.asarray([
        r["label"] for r in records
    ], dtype=np.int64)

    components = [
        r["component_id"] for r in records
    ]

    predictions = {}

    for name, root in (
        ("TFIDF", diag.TFIDF),
        ("M3", diag.RUN / "M3"),
        ("M4", diag.RUN / "M4"),
        ("M5", diag.RUN / "M5")
    ):

        predictions[name], _ = (
            diag.read_predictions(root, records)
        )

    plans = {}
    parameters = {}

    for name in VARIANTS:

        summary = pilot.load(
            output / name / "summary.json"
        )

        for filename, expected in summary[
            "file_hashes"
        ].items():

            assert pilot.sha(
                output / name / filename
            ) == expected

        info = pilot.load(
            output /
            f"{name}_intervention_summary.json"
        )

        path = output / f"{name}_intervention.jsonl"

        assert pilot.sha(path) == (
            info["predictions_sha256"]
        )

        plan_path = output / f"{name}_plan.json"

        assert pilot.sha(plan_path) == (
            info["plan_sha256"]
        )

        plans[name] = pilot.load(plan_path)

        assert summary["test_evaluated"] is False
        assert info["test_evaluated"] is False
        assert plans[name]["test_evaluated"] is False

        assert summary["seed"] == pilot.SEED
        assert summary["training_pairs"] == 24895
        assert summary["validation_pairs"] == 6250

        expected_mode = (
            "correct" if name == "XTrue"
            else "permuted"
        )

        assert plans[name][
            "training_specification"
        ] == expected_mode

        parameters[name] = (
            summary["trainable_parameters"]
        )

        items = list(pilot.rows(path))

        assert len(items) == len(records)

        for a, b in zip(items, records):

            for key in (
                "pair_id", "label",
                "component_id", "language"
            ):
                assert a[key] == b[key]

            assert a["role"] == "validation"

        for mode in ("correct", "permuted"):

            prob = np.asarray([
                r[mode + "_specification_probability"]
                for r in items
            ])

            assert np.isfinite(prob).all()
            assert np.all((prob >= 0) & (prob <= 1))

            predictions[name + "_" + mode] = prob

            actual = pilot.metrics(y, prob)

            for key in (
                "accuracy", "macro_f1", "roc_auc"
            ):

                assert abs(
                    actual[key] - info[mode][key]
                ) <= 1e-8

    assert len(set(parameters.values())) == 1

    left = plans["XTrue"]
    right = plans["XPerm"]

    for key in left:

        if key not in (
            "variant", "training_specification"
        ):

            assert left[key] == right[key], key

    metrics = {
        name: pilot.metrics(y, p)
        for name, p in predictions.items()
    }

    samples, component_count = diag.bootstrap(
        y, predictions, components
    )

    contrasts = [
        ("XTrue_correct", "TFIDF"),
        ("XTrue_correct", "M5"),
        ("XTrue_correct", "XPerm_correct"),
        ("XTrue_correct", "XTrue_permuted"),
        ("XPerm_correct", "XPerm_permuted")
    ]

    differences = {}

    for a, b in contrasts:

        lo, hi = np.quantile(
            samples[a] - samples[b],
            [0.025, 0.975]
        )

        differences[a + "_minus_" + b] = {
            "macro_f1_difference":
                metrics[a]["macro_f1"]
                - metrics[b]["macro_f1"],
            "bootstrap_95_percent_interval": [
                float(lo), float(hi)
            ]
        }

    # Difference-in-differences contrast:
    # compare specification sensitivity after
    # correct versus permuted training.

    a = "XTrue_correct"
    b = "XTrue_permuted"
    c = "XPerm_correct"
    d = "XPerm_permuted"

    interaction = (
        samples[a] - samples[b]
        - samples[c] + samples[d]
    )

    lo, hi = np.quantile(
        interaction, [0.025, 0.975]
    )

    differences["training_by_inference_interaction"] = {
        "macro_f1_difference":
            metrics[a]["macro_f1"]
            - metrics[b]["macro_f1"]
            - metrics[c]["macro_f1"]
            + metrics[d]["macro_f1"],
        "bootstrap_95_percent_interval": [
            float(lo), float(hi)
        ]
    }

    report = {
        "purpose": "exploratory_development_pilot",
        "training_seed": pilot.SEED,
        "validation_pairs": len(y),
        "validation_components": component_count,
        "bootstrap_replicates":
            diag.BOOTSTRAP_REPLICATES,
        "trainable_parameters": parameters,
        "metrics": metrics,
        "paired_contrasts": differences,
        "test_evaluated": False,
        "identical_architecture": True
    }

    pilot.save(output / "comparison.json", report)

    print("\n===== CROSS-ATTENTION COMPARISON =====")

    for name, r in metrics.items():

        print(
            f"{name:20s} "
            f"Acc={r['accuracy']:.4f} "
            f"F1={r['macro_f1']:.4f} "
            f"AUC={r['roc_auc']:.4f}"
        )

    print("\n===== PAIRED CONTRASTS =====")

    for name, r in differences.items():

        lo, hi = r[
            "bootstrap_95_percent_interval"
        ]

        print(
            f"{name:45s} "
            f"delta={r['macro_f1_difference']:+.4f} "
            f"CI=[{lo:+.4f}, {hi:+.4f}]"
        )

    print("[PASS] Identical model parameter counts")
    print("[PASS] Matched training-control plans")
    print("[PASS] Prediction files independently verified")
    print("[PASS] Component-level bootstrap completed")
    print("[PASS] No test evaluation")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--variant", choices=list(VARIANTS)
    )

    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--validate", action="store_true")

    args = p.parse_args()

    if args.self_test:

        self_test()

    elif args.validate:

        validate(args.output)

    else:

        assert args.variant and args.output

        run(args.variant, args.output)
