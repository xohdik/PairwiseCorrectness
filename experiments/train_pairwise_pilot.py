"""Validation-only controlled neural comparison pilot."""
import os as _pairwise_os

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

DATASET = AUDIT / "primary_cohort_v1_20261204_154801"

CACHE = AUDIT / "embedding_cache_fold0_v1_20261204_161409"

CONFIGS = {
    "M1": ("first", False),
    "M2": ("mean", False),
    "M3": ("hierarchical", False),
    "M4": ("mean", True),
    "M5": ("hierarchical", True)
}

SEED = 42
BATCH = 128
EPOCHS = 20
PATIENCE = 5
LR = 3e-4
WEIGHT_DECAY = 1e-4

DIM = 768
HIDDEN = 128
MAX_WINDOWS = 17


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def load(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def rows(path):

    with path.open(encoding="utf-8") as f:

        for line in f:

            if line.strip():
                yield json.loads(line)


def save(path, value):

    path.write_text(
        json.dumps(
            value, indent=2, sort_keys=True
        ) + "\n",
        encoding="utf-8"
    )


def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PairwiseModel(nn.Module):

    def __init__(self, aggregation, specification):

        super().__init__()

        self.aggregation = aggregation
        self.specification = specification

        self.projection = nn.Sequential(
            nn.Linear(DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU()
        )

        if aggregation == "hierarchical":

            self.positions = nn.Parameter(
                torch.zeros(
                    1, MAX_WINDOWS, HIDDEN
                )
            )

            nn.init.normal_(
                self.positions, std=0.02
            )

            layer = nn.TransformerEncoderLayer(
                d_model=HIDDEN,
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

        self.scorer = nn.Sequential(
            nn.Linear(4 * HIDDEN, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN, 1)
        )

    def aggregate(self, x, counts):

        assert x.ndim == 3

        if self.aggregation == "first":

            return self.projection(x[:, 0])

        weights = counts.unsqueeze(-1).float()

        if self.aggregation == "mean":

            pooled = (
                (x * weights).sum(dim=1)
                / weights.sum(dim=1)
            )

            return self.projection(pooled)

        width = x.shape[1]

        h = (
            self.projection(x)
            + self.positions[:, :width]
        )

        h = self.hierarchy(
            h,
            src_key_padding_mask=(counts == 0)
        )

        return (
            (h * weights).sum(dim=1)
            / weights.sum(dim=1)
        )

    def score(self, code, spec):

        features = torch.cat([
            code,
            spec,
            code * spec,
            torch.abs(code - spec)
        ], dim=-1)

        return self.scorer(
            features
        ).squeeze(-1)

    def forward(self, a, ac, b, bc, s=None, sc=None):

        ha = self.aggregate(a, ac)
        hb = self.aggregate(b, bc)

        if self.specification:

            assert s is not None and sc is not None

            hs = self.aggregate(s, sc)

        else:

            hs = torch.zeros_like(ha)

        return (
            self.score(hb, hs)
            - self.score(ha, hs)
        )


def self_test():

    seed_everything(SEED)

    a = torch.randn(3, 3, DIM)
    b = torch.randn(3, 3, DIM)
    s = torch.randn(3, 3, DIM)

    counts = torch.tensor([
        [510, 30, 0],
        [400, 0, 0],
        [510, 510, 80]
    ])

    for name, (aggregation, spec) in CONFIGS.items():

        model = PairwiseModel(
            aggregation, spec
        ).eval()

        with torch.no_grad():

            logits = model(
                a, counts,
                b, counts,
                s, counts
            )

            swapped = model(
                b, counts,
                a, counts,
                s, counts
            )

            identical = model(
                a, counts,
                a, counts,
                s, counts
            )

            assert torch.allclose(
                logits,
                -swapped,
                atol=1e-6,
                rtol=0
            )

            assert torch.allclose(
                identical,
                torch.zeros_like(identical),
                atol=1e-6
            )

            padded = a.clone()
            padded[counts == 0] = 10000

            modified = model(
                padded, counts,
                b, counts,
                s, counts
            )

            assert torch.allclose(
                logits, modified,
                atol=1e-5,
                rtol=0
            )

            changed_spec = model(
                a, counts,
                b, counts,
                s + 0.5 * torch.randn_like(s),
                counts
            )

            if spec:

                assert not torch.allclose(
                    logits, changed_spec
                )

            else:

                assert torch.equal(
                    logits, changed_spec
                )

        model.train()

        logits = model(
            a, counts,
            b, counts,
            s, counts
        )

        loss = nn.functional.binary_cross_entropy_with_logits(
            logits,
            torch.tensor([0., 1., 0.])
        )

        loss.backward()

        assert all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )

        print(
            f"[PASS] {name}: "
            "swap, identical-input, padding, "
            "specification and gradient tests"
        )


def load_data(device):

    ds = load(DATASET / "summary.json")
    cs = load(CACHE / "summary.json")
    plan = load(CACHE / "plan.json")

    assert ds["development_pilot_allowed"]

    assert cs["status"] == (
        "verified_development_cache"
    )

    assert cs["complete_token_coverage"]
    assert cs["test_encoded"] is False
    assert cs["test_evaluated"] is False

    assert sha(CACHE / "plan.json") == \
        cs["plan_sha256"]

    assert sha(DATASET / "summary.json") == \
        plan["dataset_summary_sha256"]

    assert cs["model_state_sha256"] == \
        plan["model_state_sha256"]

    assert cs["tokenizer_backend_sha256"] == \
        plan["tokenizer_backend_sha256"]

    total = cs["document_count"]

    assert total == 63986

    # Store the complete development cache on the GPU.
    # Frozen input vectors do not require gradients.

    features = np.zeros(
        (total, MAX_WINDOWS, DIM),
        dtype=np.float32
    )

    counts = np.zeros(
        (total, MAX_WINDOWS),
        dtype=np.int32
    )

    lookup = {}
    roles = {}
    token_counts = {}
    offset = 0

    for report in cs["shards"]:

        shard = report["shard"]

        root = CACHE / f"shard_{shard}"

        assert report == load(
            root / "summary.json"
        )

        assert report["test_encoded"] is False

        for name, expected in report[
            "file_hashes"
        ].items():

            assert sha(root / name) == expected

        windows = np.load(
            root / "windows.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        weights = np.load(
            root / "window_token_counts.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        docs = list(rows(
            root / "documents.jsonl"
        ))

        assert len(docs) == \
            report["document_count"]

        assert windows.shape == (
            report["window_count"], DIM
        )

        assert windows.dtype == np.float32

        for d in docs:

            key = d["document_id"]

            assert key not in lookup
            assert d["role"] in (
                "train", "validation"
            )

            start = d["window_start"]
            end = d["window_end"]

            n = end - start

            assert 1 <= n <= MAX_WINDOWS

            assert int(
                weights[start:end].sum()
            ) == d["tokens"] - 2

            features[offset, :n] = \
                windows[start:end]

            counts[offset, :n] = \
                weights[start:end]

            lookup[key] = offset
            roles[key] = d["role"]
            token_counts[key] = d["tokens"]

            offset += 1

        print(
            "[PASS] Cache shard verified:", shard,
            flush=True
        )

    assert offset == total

    pair_file = DATASET / "pairs_k1.jsonl"

    assert sha(pair_file) == \
        ds["file_hashes"][pair_file.name]

    assert sha(pair_file) == (
        "6aca6c6b9d6d0cc014b030148ab26c6da"
        "988b32eeb8fa5152a78b1e467ba5ada"
    )

    records = {
        "train": [],
        "validation": []
    }

    indices = {
        "train": [],
        "validation": []
    }

    skipped = 0
    used = set()

    for r in rows(pair_file):

        role = r["fold_roles"][0]

        if role == "test":
            skipped += 1
            continue

        keys = [
            "code:" + r["left_sha256"],
            "code:" + r["right_sha256"],
            "specification:" +
            r["specification_sha256"]
        ]

        assert all(
            roles[key] == role
            for key in keys
        )

        assert token_counts[keys[0]] == \
            r["left_tokens"]

        assert token_counts[keys[1]] == \
            r["right_tokens"]

        used.update(keys)

        indices[role].append([
            lookup[key] for key in keys
        ])

        records[role].append(r)

    assert used == set(lookup)

    assert len(records["train"]) == 24895
    assert len(records["validation"]) == 6250
    assert skipped == 7905

    arrays = {}

    for role in records:

        arrays[role] = (
            torch.tensor(
                indices[role],
                dtype=torch.long,
                device=device
            ),
            torch.tensor(
                [r["label"] for r in records[role]],
                dtype=torch.float32,
                device=device
            )
        )

    x = torch.from_numpy(features).to(device)
    c = torch.from_numpy(counts).to(device)

    del features, counts

    assert not x.requires_grad

    print("[PASS] All development documents reconciled")
    print("[PASS] Pair-to-embedding alignment verified")
    print("[PASS] Held-out test pairs excluded")

    print(
        "GPU representation cache GiB:",
        round(
            x.numel() * x.element_size() / 1024**3,
            3
        ),
        flush=True
    )

    return x, c, arrays, records


def forward_indices(model, x, c, ids, swap=False):

    a, b, s = ids.unbind(dim=1)

    if swap:

        a, b = b, a

    if model.specification:

        return model(
            x[a], c[a],
            x[b], c[b],
            x[s], c[s]
        )

    return model(
        x[a], c[a],
        x[b], c[b]
    )


def metrics(y, prob):

    pred = (prob > 0.5).astype(np.int64)

    return {
        "pairs": len(y),
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "macro_f1": float(
            f1_score(
                y, pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc": (
            float(roc_auc_score(y, prob))
            if len(set(y)) == 2
            else None
        )
    }


@torch.inference_mode()
def evaluate(model, x, c, ids, y, check_swap=False):

    model.eval()

    probabilities = []
    errors = []
    total_loss = 0.0

    for start in range(0, len(y), BATCH):

        ix = ids[start:start+BATCH]
        target = y[start:start+BATCH]

        logits = forward_indices(
            model, x, c, ix
        )

        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, target,
            reduction="sum"
        )

        total_loss += float(loss.item())

        prob = logits.sigmoid()

        probabilities.append(
            prob.cpu().numpy()
        )

        if check_swap:

            swapped = forward_indices(
                model, x, c, ix,
                swap=True
            ).sigmoid()

            errors.append(
                float(
                    (prob + swapped - 1)
                    .abs().max().item()
                )
            )

    prob = np.concatenate(probabilities)
    target = y.cpu().numpy().astype(int)

    assert np.isfinite(prob).all()

    result = metrics(target, prob)
    result["loss"] = total_loss / len(y)

    swap_error = max(errors) if errors else None

    return result, prob, swap_error


def train(name, output, device, data):

    seed_everything(SEED)

    aggregation, specification = CONFIGS[name]

    x, c, arrays, records = data

    train_ids, train_y = arrays["train"]
    val_ids, val_y = arrays["validation"]

    model = PairwiseModel(
        aggregation, specification
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    loss_fn = nn.BCEWithLogitsLoss()

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    root = output / name
    root.mkdir(exist_ok=False)

    history = []
    best_f1 = -1.0
    best_epoch = None
    best_state = None
    stale = 0

    started = time.perf_counter()

    torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n===== TRAIN {name} =====\n"
        f"Aggregation: {aggregation}\n"
        f"Specification: {specification}\n"
        f"Trainable parameters: {parameters:,}",
        flush=True
    )

    for epoch in range(1, EPOCHS + 1):

        model.train()

        order = torch.randperm(
            len(train_y),
            generator=generator
        ).to(device)

        total_loss = 0.0

        for start in range(
            0, len(order), BATCH
        ):

            selection = order[start:start+BATCH]

            ids = train_ids[selection]
            target = train_y[selection]

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = forward_indices(
                model, x, c, ids
            )

            loss = loss_fn(logits, target)

            assert torch.isfinite(loss)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True
            )

            optimizer.step()

            total_loss += (
                float(loss.item())
                * len(selection)
            )

        val, _, _ = evaluate(
            model, x, c,
            val_ids, val_y
        )

        entry = {
            "epoch": epoch,
            "train_loss":
                total_loss / len(train_y),
            "validation_loss": val["loss"],
            "validation_accuracy": val["accuracy"],
            "validation_macro_f1": val["macro_f1"],
            "validation_roc_auc": val["roc_auc"]
        }

        history.append(entry)

        save(root / "history.json", history)

        print(
            f"{name} | Epoch {epoch:02d} | "
            f"Train loss {entry['train_loss']:.4f} | "
            f"Val loss {val['loss']:.4f} | "
            f"Val Acc {val['accuracy']:.4f} | "
            f"Val F1 {val['macro_f1']:.4f}",
            flush=True
        )

        if val["macro_f1"] > best_f1 + 1e-8:

            best_f1 = val["macro_f1"]
            best_epoch = epoch

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            torch.save(
                best_state,
                root / "best_model.pt"
            )

            stale = 0

        else:

            stale += 1

            if stale >= PATIENCE:

                print(
                    f"{name}: early stopping",
                    flush=True
                )

                break

    assert best_state is not None

    model.load_state_dict(best_state)

    overall, prob, swap_error = evaluate(
        model, x, c,
        val_ids, val_y,
        check_swap=True
    )

    assert abs(
        overall["macro_f1"] - best_f1
    ) < 1e-8

    assert swap_error <= 1e-5

    y = val_y.cpu().numpy().astype(int)

    languages = np.asarray([
        r["language"]
        for r in records["validation"]
    ])

    per_language = {}

    for lang in sorted(set(languages)):

        mask = languages == lang

        per_language[lang] = metrics(
            y[mask], prob[mask]
        )

    pred = (prob > 0.5).astype(int)

    with (root / "validation_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for i, r in enumerate(
            records["validation"]
        ):

            f.write(json.dumps({
                "pair_id": r["pair_id"],
                "problem_id": r["problem_id"],
                "component_id": r["component_id"],
                "language": r["language"],
                "slot": r["slot"],
                "label": int(y[i]),
                "prediction": int(pred[i]),
                "probability_right_accepted":
                    float(prob[i]),
                "role": "validation"
            }, sort_keys=True) + "\n")

    report = {
        "model_id": name,
        "purpose": "development_pilot",
        "aggregation": aggregation,
        "specification": specification,
        "encoder": "frozen_graphcodebert",
        "seed": SEED,
        "fold": 0,
        "reuse_limit": 1,
        "trainable_parameters": parameters,
        "training_pairs": len(train_y),
        "validation_pairs": len(val_y),
        "test_pairs_not_evaluated": 7905,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "batch_size": BATCH,
        "learning_rate": LR,
        "weight_decay": WEIGHT_DECAY,
        "early_stopping_patience": PATIENCE,
        "validation_accuracy":
            overall["accuracy"],
        "validation_macro_f1":
            overall["macro_f1"],
        "validation_roc_auc":
            overall["roc_auc"],
        "validation_loss":
            overall["loss"],
        "validation_ties": int(
            np.sum(prob == 0.5)
        ),
        "tie_policy": "predict_label_0",
        "per_language": per_language,
        "maximum_swap_probability_error":
            swap_error,
        "checkpoint_selection":
            "validation_macro_f1",
        "gpu": torch.cuda.get_device_name(device),
        "precision": "float32",
        "torch_version": torch.__version__,
        "dataset_sha256":
            sha(DATASET / "pairs_k1.jsonl"),
        "cache_summary_sha256":
            sha(CACHE / "summary.json"),
        "training_script_sha256":
            sha(Path(__file__)),
        "peak_reserved_mib":
            torch.cuda.max_memory_reserved(device)
            / 1024**2,
        "elapsed_seconds":
            time.perf_counter() - started,
        "test_evaluated": False,
        "file_hashes": {
            p.name: sha(p)
            for p in sorted(root.iterdir())
            if p.is_file()
        }
    }

    save(root / "summary.json", report)

    print(json.dumps(report, indent=2))

    print(
        f"[PASS] {name}: "
        "best validation checkpoint restored",
        flush=True
    )

    print(
        f"[PASS] {name}: "
        "directional probabilities verified",
        flush=True
    )

    del model, optimizer, best_state

    torch.cuda.empty_cache()


def validate(output):

    tfidf = load(
        AUDIT /
        "tfidf_baseline_pilot_20261204_155654" /
        "summary.json"
    )

    reference_path = (
        AUDIT /
        "tfidf_baseline_pilot_20261204_155654" /
        "validation_predictions.jsonl"
    )

    assert sha(reference_path) == \
        tfidf["file_hashes"][reference_path.name]

    assert tfidf["dataset_sha256"] == \
        sha(DATASET / "pairs_k1.jsonl")

    assert tfidf["test_evaluated"] is False

    reference_rows = list(rows(reference_path))

    reference = {
        r["pair_id"]: (
            r["label"],
            r["language"],
            r["component_id"]
        )
        for r in reference_rows
    }

    assert len(reference) == len(reference_rows) == 6250

    results = {}

    for name in CONFIGS:

        root = output / name
        s = load(root / "summary.json")

        assert s["model_id"] == name
        assert s["test_evaluated"] is False
        assert s["training_pairs"] == 24895
        assert s["validation_pairs"] == 6250

        assert (
            s["aggregation"],
            s["specification"]
        ) == CONFIGS[name]

        assert s["dataset_sha256"] == \
            tfidf["dataset_sha256"]

        assert s["cache_summary_sha256"] == \
            sha(CACHE / "summary.json")

        for filename, expected in s[
            "file_hashes"
        ].items():

            assert sha(root / filename) == expected

        predictions = list(rows(
            root / "validation_predictions.jsonl"
        ))

        observed = {
            r["pair_id"]: (
                r["label"],
                r["language"],
                r["component_id"]
            )
            for r in predictions
        }

        assert len(predictions) == 6250
        assert observed == reference

        assert all(
            r["role"] == "validation"
            for r in predictions
        )

        y = np.asarray([
            r["label"] for r in predictions
        ])

        prob = np.asarray([
            r["probability_right_accepted"]
            for r in predictions
        ])

        assert np.isfinite(prob).all()
        assert np.all((prob >= 0) & (prob <= 1))

        assert all(
            r["prediction"] == int(p > 0.5)
            for r, p in zip(predictions, prob)
        )

        actual = metrics(y, prob)

        for key in ("accuracy", "macro_f1", "roc_auc"):

            assert abs(
                actual[key]
                - s["validation_" + key]
            ) < 1e-8

        history = load(root / "history.json")

        assert s["best_epoch"] == max(
            history,
            key=lambda r: (
                r["validation_macro_f1"],
                -r["epoch"]
            )
        )["epoch"]

        results[name] = {
            "accuracy": s["validation_accuracy"],
            "macro_f1": s["validation_macro_f1"],
            "roc_auc": s["validation_roc_auc"],
            "best_epoch": s["best_epoch"],
            "trainable_parameters":
                s["trainable_parameters"],
            "macro_f1_difference_from_tfidf":
                s["validation_macro_f1"]
                - tfidf["validation_macro_f1"]
        }

        print(
            "[PASS] Matched validation results:", name
        )

    report = {
        "purpose": "development_only",
        "fold": 0,
        "seed": SEED,
        "reuse_limit": 1,
        "tfidf_macro_f1":
            tfidf["validation_macro_f1"],
        "neural_results": results,
        "test_evaluated": False,
        "matched_validation_population": True
    }

    save(output / "comparison.json", report)

    print("\n===== MODEL COMPARISON =====")

    print(
        f"{'Model':<10}"
        f"{'Accuracy':>12}"
        f"{'Macro-F1':>12}"
        f"{'ROC-AUC':>12}"
        f"{'Epoch':>8}"
    )

    for name, r in results.items():

        print(
            f"{name:<10}"
            f"{r['accuracy']:>12.4f}"
            f"{r['macro_f1']:>12.4f}"
            f"{r['roc_auc']:>12.4f}"
            f"{r['best_epoch']:>8}"
        )

    print("[PASS] All five model outputs verified")
    print("[PASS] Identical TF-IDF validation population")
    print("[PASS] No test predictions generated")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--models",
        nargs="+",
        choices=list(CONFIGS)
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

        assert args.models
        assert args.output is not None

        assert torch.cuda.is_available()

        device = torch.device("cuda:0")

        torch.backends.cuda.matmul.allow_tf32 = False

        data = load_data(device)

        for name in args.models:

            train(
                name, args.output,
                device, data
            )
