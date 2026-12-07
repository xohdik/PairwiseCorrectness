"""Frozen random-weight encoder development control."""
import os as _pairwise_os

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from transformers import AutoConfig, AutoModel

import benchmark_chunk_encoder as bench
import build_embedding_cache as cache
import train_pairwise_pilot as pilot
import diagnose_pairwise_pilot as diag
import train_cross_attention_pilot as cross


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

PRETRAINED = (
    AUDIT / "embedding_cache_fold0_v1_20261204_161409"
)

PRETRAINED_PILOT = (
    AUDIT / "chunk_encoder_pilot_20261204_160416"
)

NEURAL = (
    AUDIT / "neural_comparison_pilot_20261204_165132"
)

CROSS = (
    AUDIT / "cross_attention_pilot_20261205_131151"
)

ENCODER_SEED = 2026

PRETRAINED_HASH = (
    "bf3aa1f2d0a0d34dbbc169a95857e0bd"
    "752d14c7c69f254f1caa78d659973ce4"
)


def make_random_model():

    config = AutoConfig.from_pretrained(
        bench.MODEL,
        local_files_only=True
    )

    # Load architecture configuration only.
    # No pretrained weight tensors are loaded.

    with torch.random.fork_rng(devices=[]):

        torch.random.default_generator.manual_seed(
            ENCODER_SEED
        )

        model = AutoModel.from_config(
            config,
            add_pooling_layer=False
        )

    model.float()
    model.requires_grad_(False)
    model.eval()

    assert model.config.hidden_size == 768
    assert model.config.max_position_embeddings == 514

    return model


def self_test():

    a = make_random_model()
    ha = bench.model_fingerprint(a)

    parameters = sum(
        p.numel() for p in a.parameters()
    )

    del a

    b = make_random_model()
    hb = bench.model_fingerprint(b)

    del b

    assert ha == hb
    assert ha != PRETRAINED_HASH

    print("[PASS] Deterministic random initialization")
    print("[PASS] Random weights differ from pretrained weights")
    print("Encoder parameters:", parameters)
    print("Random encoder SHA256:", ha)

    return ha


def prepare(root):

    random_hash = self_test()

    summary = cache.load(
        PRETRAINED / "summary.json"
    )

    plan = cache.load(
        PRETRAINED / "plan.json"
    )

    assert summary["status"] == (
        "verified_development_cache"
    )

    assert cache.file_hash(
        PRETRAINED / "plan.json"
    ) == summary["plan_sha256"]

    assert plan["model_state_sha256"] == (
        PRETRAINED_HASH
    )

    assert plan["document_count"] == 63986
    assert plan["total_windows"] == 114195
    assert plan["test_encoding_allowed"] is False

    cache.verify_files(
        PRETRAINED,
        plan["manifest_hashes"]
    )

    root.mkdir(parents=True, exist_ok=False)

    for filename in plan["manifest_hashes"]:

        shutil.copy2(
            PRETRAINED / filename,
            root / filename
        )

        manifest = cache.load(root / filename)

        assert all(
            r["role"] in ("train", "validation")
            for r in manifest
        )

    plan["model_state_sha256"] = random_hash

    plan["encoder_initialization"] = (
        "random_from_configuration"
    )

    plan["encoder_seed"] = ENCODER_SEED

    plan["pretrained_weights_loaded"] = False

    plan["matched_pretrained_plan_sha256"] = (
        summary["plan_sha256"]
    )

    cache.save(root / "plan.json", plan)

    print(json.dumps(plan, indent=2))

    print("[PASS] Identical extraction manifests")
    print("[PASS] Held-out test inputs excluded")
    print("[PASS] Random encoder extraction plan")


def configure_cache(root):

    plan = cache.load(root / "plan.json")

    assert plan["encoder_initialization"] == (
        "random_from_configuration"
    )

    assert plan["encoder_seed"] == ENCODER_SEED

    cache.MODEL_HASH = plan["model_state_sha256"]

    assert cache.MODEL_HASH != PRETRAINED_HASH

    def load_random(*args, **kwargs):

        model = make_random_model()

        assert bench.model_fingerprint(model) == (
            cache.MODEL_HASH
        )

        # Compatibility adapter for the existing worker.
        # These fields do not represent checkpoint loading.
        # This model was initialized from configuration only.

        info = {
            "missing_keys": [],
            "mismatched_keys": [],
            "error_msgs": [],
            "unexpected_keys": []
        }

        return model, info

    cache.AutoModel = SimpleNamespace(
        from_pretrained=load_random
    )


def worker(root, shard):

    configure_cache(root)

    print(
        "[INFO] Using random initialization; "
        "no pretrained checkpoint loaded",
        flush=True
    )

    cache.worker(root, shard)

    path = root / f"shard_{shard}" / "summary.json"

    s = cache.load(path)

    s["encoder_initialization"] = (
        "random_from_configuration"
    )

    s["encoder_seed"] = ENCODER_SEED
    s["pretrained_weights_loaded"] = False

    cache.save(path, s)


def reference(root):

    configure_cache(root)

    device = torch.device("cuda:0")

    assert torch.cuda.is_available()

    torch.backends.cuda.matmul.allow_tf32 = False

    model = make_random_model()

    assert bench.model_fingerprint(model) == (
        cache.MODEL_HASH
    )

    model.to(device)

    tokenizer = bench.AutoTokenizer.from_pretrained(
        bench.MODEL,
        local_files_only=True,
        use_fast=True
    )

    assert bench.sha(
        tokenizer.backend_tokenizer.to_str().encode()
    ) == cache.TOKENIZER_HASH

    sample = bench.collect_sample(
        cache.DATASET,
        cache.POOL,
        cache.SOURCES
    )

    documents, windows = bench.tokenize_sample(
        sample, tokenizer
    )

    old_summary = cache.load(
        PRETRAINED_PILOT / "summary.json"
    )

    cache.verify_files(
        PRETRAINED_PILOT,
        old_summary["file_hashes"]
    )

    old_documents = cache.load(
        PRETRAINED_PILOT / "sample_documents.json"
    )

    # The benchmark must reproduce the same tokenized
    # documents and window order as the pretrained pilot.

    assert json.dumps(
        documents, sort_keys=True
    ) == json.dumps(
        old_documents, sort_keys=True
    )

    assert len(documents) == 107
    assert len(windows) == 522

    result, report = bench.benchmark(
        model,
        windows,
        tokenizer,
        device,
        cache.BATCH
    )

    dest = root / "random_reference"
    dest.mkdir(exist_ok=False)

    cache.save(
        dest / "sample_documents.json",
        documents
    )

    np.savez(
        dest / "sample_embeddings.npz",
        window_embeddings=result
    )

    with np.load(
        PRETRAINED_PILOT / "sample_embeddings.npz",
        allow_pickle=False
    ) as data:

        pretrained = data["window_embeddings"]

    assert pretrained.shape == result.shape

    difference = float(
        np.abs(pretrained - result).mean()
    )

    assert difference > 1e-4

    report.update({
        "model_state_sha256": cache.MODEL_HASH,
        "encoder_seed": ENCODER_SEED,
        "pretrained_weights_loaded": False,
        "mean_absolute_difference_from_pretrained":
            difference,
        "file_hashes": {
            p.name: cache.file_hash(p)
            for p in dest.iterdir()
            if p.is_file()
        }
    })

    cache.save(dest / "summary.json", report)

    print(json.dumps(report, indent=2))

    print("[PASS] Random benchmark token alignment")
    print("[PASS] Random and pretrained features differ")


def validate_cache(root):

    configure_cache(root)

    ref = root / "random_reference"

    s = cache.load(ref / "summary.json")

    assert s["model_state_sha256"] == (
        cache.MODEL_HASH
    )

    cache.verify_files(ref, s["file_hashes"])

    # Use the random-weight benchmark as the reference,
    # not the original pretrained embeddings.

    cache.PILOT = ref

    cache.validate(root)

    summary = cache.load(root / "summary.json")

    assert summary["document_count"] == 63986
    assert summary["window_count"] == 114195
    assert summary["benchmark_documents_reproduced"] == 107
    assert summary["complete_token_coverage"]
    assert summary["test_encoded"] is False

    # Compare every document's token identity and
    # window layout with the pretrained cache.

    for shard in (0, 1):

        a = PRETRAINED / f"shard_{shard}"
        b = root / f"shard_{shard}"

        original = cache.load(a / "summary.json")

        cache.verify_files(a, original["file_hashes"])

        left = list(cache.rows(
            a / "documents.jsonl"
        ))

        right = list(cache.rows(
            b / "documents.jsonl"
        ))

        assert left == right

        for name in (
            "document_offsets.npy",
            "window_token_counts.npy"
        ):

            assert np.array_equal(
                np.load(a / name, allow_pickle=False),
                np.load(b / name, allow_pickle=False)
            )

        print(
            "[PASS] Exact pretrained/random "
            "token alignment, shard", shard
        )

    summary["encoder_initialization"] = (
        "random_from_configuration"
    )

    summary["encoder_seed"] = ENCODER_SEED
    summary["pretrained_weights_loaded"] = False

    summary["matched_pretrained_cache_sha256"] = (
        cache.file_hash(
            PRETRAINED / "summary.json"
        )
    )

    cache.save(root / "summary.json", summary)

    print("[PASS] Random representation cache validated")


def train(root, name):

    # Existing trainer expects the same data layout.
    # Switch only its cache and model condition.

    pilot.CACHE = root

    summary = cache.load(root / "summary.json")

    assert summary["pretrained_weights_loaded"] is False
    assert summary["model_state_sha256"] != PRETRAINED_HASH

    device = torch.device("cuda:0")

    assert torch.cuda.is_available()

    torch.backends.cuda.matmul.allow_tf32 = False

    if name == "R-M1":

        pilot.CONFIGS[name] = (
            "first", False
        )

    elif name == "R-XTrue":

        pilot.CONFIGS[name] = (
            "cross_attention", True
        )

        pilot.PairwiseModel = (
            cross.CrossAttentionModel
        )

    else:

        raise ValueError(name)

    output = root / "models"
    output.mkdir(exist_ok=True)

    data = pilot.load_data(device)

    pilot.train(
        name,
        output,
        device,
        data
    )

    path = output / name / "summary.json"

    report = pilot.load(path)

    # Correct the inherited trainer's default encoder
    # label to describe the actual experimental arm.

    report["encoder"] = "frozen_random_roberta"

    report["encoder_initialization"] = (
        "random_from_configuration"
    )

    report["encoder_seed"] = ENCODER_SEED

    report["encoder_state_sha256"] = (
        summary["model_state_sha256"]
    )

    report["pretrained_weights_loaded"] = False

    report["control_script_sha256"] = (
        pilot.sha(Path(__file__))
    )

    report["cross_attention_script_sha256"] = (
        pilot.sha(Path(cross.__file__))
    )

    pilot.save(path, report)

    print("[PASS] Random encoder training completed", name)


def compare(root):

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

    conditions = {
        "M1": NEURAL / "M1",
        "R-M1": root / "models" / "R-M1",
        "XTrue": CROSS / "XTrue",
        "R-XTrue": root / "models" / "R-XTrue"
    }

    predictions = {}
    reports = {}

    for name, path in conditions.items():

        p, s = diag.read_predictions(
            path, records
        )

        for filename, expected in s[
            "file_hashes"
        ].items():

            assert pilot.sha(
                path / filename
            ) == expected

        predictions[name] = p
        reports[name] = s

        if name.startswith("R-"):

            assert s["pretrained_weights_loaded"] is False

            assert s["cache_summary_sha256"] == (
                pilot.sha(root / "summary.json")
            )

    contrasts = [
        ("M1", "R-M1"),
        ("XTrue", "R-XTrue")
    ]

    for a, b in contrasts:

        for field in (
            "seed",
            "fold",
            "reuse_limit",
            "aggregation",
            "specification",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "early_stopping_patience",
            "trainable_parameters",
            "training_pairs",
            "validation_pairs"
        ):

            assert reports[a][field] == (
                reports[b][field]
            ), field

    metrics = {
        name: pilot.metrics(y, p)
        for name, p in predictions.items()
    }

    samples, n_components = diag.bootstrap(
        y, predictions, components
    )

    effects = {}

    for a, b in contrasts:

        delta = (
            metrics[a]["macro_f1"]
            - metrics[b]["macro_f1"]
        )

        lo, hi = np.quantile(
            samples[a] - samples[b],
            [0.025, 0.975]
        )

        effects[a + "_minus_" + b] = {
            "macro_f1_difference": delta,
            "bootstrap_95_percent_interval": [
                float(lo), float(hi)
            ]
        }

    result = {
        "purpose": "exploratory_pretraining_control",
        "encoder_initialization_seed": ENCODER_SEED,
        "prediction_head_seed": pilot.SEED,
        "validation_pairs": len(y),
        "validation_components": n_components,
        "bootstrap_replicates":
            diag.BOOTSTRAP_REPLICATES,
        "metrics": metrics,
        "paired_contrasts": effects,
        "matched_head_parameter_counts": True,
        "test_evaluated": False
    }

    pilot.save(
        root / "comparison.json",
        result
    )

    print("\n===== PRETRAINING CONTROL =====")

    for name, m in metrics.items():

        print(
            f"{name:12s} "
            f"Acc={m['accuracy']:.4f} "
            f"F1={m['macro_f1']:.4f} "
            f"AUC={m['roc_auc']:.4f}"
        )

    print("\n===== PAIRED CONTRASTS =====")

    print(json.dumps(effects, indent=2))

    print("[PASS] Matched prediction-head configurations")
    print("[PASS] All prediction checksums verified")
    print("[PASS] Component-level uncertainty estimated")
    print("[PASS] No held-out test evaluation")
    print("Output:", root)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=(
            "self-test",
            "prepare",
            "worker",
            "reference",
            "validate-cache",
            "train",
            "compare"
        ),
        required=True
    )

    p.add_argument("--output", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1))
    p.add_argument("--model", choices=("R-M1", "R-XTrue"))

    a = p.parse_args()

    if a.stage == "self-test":
        self_test()

    elif a.stage == "prepare":
        prepare(a.output)

    elif a.stage == "worker":
        worker(a.output, a.shard)

    elif a.stage == "reference":
        reference(a.output)

    elif a.stage == "validate-cache":
        validate_cache(a.output)

    elif a.stage == "train":
        train(a.output, a.model)

    elif a.stage == "compare":
        compare(a.output)
