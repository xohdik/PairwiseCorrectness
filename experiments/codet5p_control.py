"""Matched-population CodeT5+ backbone control."""
import os as _pairwise_os

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from huggingface_hub import HfApi, hf_hub_download
from transformers import (
    AutoConfig,
    AutoTokenizer,
    T5ForConditionalGeneration
)

import benchmark_chunk_encoder as bench
import build_embedding_cache as cache
import train_pairwise_pilot as pilot
import diagnose_pairwise_pilot as diag
import train_cross_attention_pilot as cross


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

PREPARATION = (
    AUDIT / "codet5p_preparation_20261205_141851"
)

PRETRAINED = (
    AUDIT / "embedding_cache_fold0_v1_20261204_161409"
)

NEURAL = (
    AUDIT / "neural_comparison_pilot_20261204_165132"
)

MODEL = "Salesforce/codet5p-220m"

REVISION = "2b92f36e2782341a50551759fdba0dd15e821f99"

SAFE_REVISION = "42ede54d87d48551b11541b1d4f8693982f05a29"

SAFE_SHA256 = (
    "be313166d096ba4188fff3b80cd6f756"
    "74025b497b0a8b42119042addc883108"
)

TOKENIZER_SHA256 = (
    "c052c0a840811790fcf6528cc9d6d56"
    "f1648faa610bc1bf9f2324e9fd8c23b74"
)

MAX_WINDOWS = 22
CAPACITY = 510
BATCH = 4


def prep_inventory():

    s = cache.load(PREPARATION / "summary.json")

    path = PREPARATION / "documents.jsonl"

    assert cache.file_hash(path) == s["documents_sha256"]

    assert s["revision"] == REVISION

    assert s["tokenizer_backend_sha256"] == TOKENIZER_SHA256

    assert s["population_changed"] is False
    assert s["test_encoded"] is False

    records = list(cache.rows(path))

    inventory = {
        r["document_id"]: r for r in records
    }

    assert len(inventory) == len(records) == 63986

    assert sum(
        r["codet5_windows"]
        for r in records
    ) == 102750

    assert all(
        r["role"] in ("train", "validation")
        for r in records
    )

    return s, inventory


def remote_lfs_sha(revision, filename):

    info = HfApi().model_info(
        MODEL,
        revision=revision,
        files_metadata=True
    )

    for f in info.siblings:

        if f.rfilename != filename:
            continue

        lfs = f.lfs

        assert lfs is not None

        if isinstance(lfs, dict):
            digest = lfs["sha256"]
        else:
            digest = lfs.sha256

        assert len(digest) == 64

        return digest

    raise RuntimeError(
        f"Missing file {filename} at {revision}"
    )


def download_weights():

    original = remote_lfs_sha(
        REVISION, "pytorch_model.bin"
    )

    converted_original = remote_lfs_sha(
        SAFE_REVISION, "pytorch_model.bin"
    )

    assert original == converted_original, (
        "Original checkpoint differs between revisions"
    )

    assert remote_lfs_sha(
        SAFE_REVISION, "model.safetensors"
    ) == SAFE_SHA256

    print("[PASS] Original weight-file identity verified")

    path = Path(hf_hub_download(
        repo_id=MODEL,
        revision=SAFE_REVISION,
        filename="model.safetensors"
    ))

    assert cache.file_hash(path) == SAFE_SHA256

    print("[PASS] SafeTensors checksum verified")

    return path, original


def load_encoder(snapshot, weights):

    assert cache.file_hash(weights) == SAFE_SHA256

    config = AutoConfig.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False
    )

    assert config.model_type == "t5"
    assert config.d_model == 768

    full, info = (
        T5ForConditionalGeneration.from_pretrained(
            str(weights.parent),
            config=config,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
            output_loading_info=True
        )
    )

    assert not info["missing_keys"], info
    assert not info["mismatched_keys"], info
    assert not info["error_msgs"], info
    assert not info["unexpected_keys"], info

    encoder = full.get_encoder()

    encoder.float()
    encoder.eval()
    encoder.requires_grad_(False)

    assert all(
        not p.requires_grad
        for p in encoder.parameters()
    )

    return encoder


def load_tokenizer(snapshot):

    tokenizer = AutoTokenizer.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True
    )

    assert bench.sha(
        tokenizer.backend_tokenizer.to_str().encode()
    ) == TOKENIZER_SHA256

    assert tokenizer.num_special_tokens_to_add(
        pair=False
    ) == 2

    assert tokenizer.pad_token_id is not None

    # Verify that the pooling helper can exclude
    # exactly one prefix and one suffix token.

    ids = tokenizer(
        "int main() { return 0; }",
        add_special_tokens=False
    )["input_ids"]

    wrapped = tokenizer.build_inputs_with_special_tokens(ids)

    assert wrapped[1:-1] == ids

    return tokenizer


def prepare(root):

    s, inventory = prep_inventory()

    old_summary = cache.load(
        PRETRAINED / "summary.json"
    )

    plan = cache.load(PRETRAINED / "plan.json")

    assert cache.file_hash(
        PRETRAINED / "plan.json"
    ) == old_summary["plan_sha256"]

    cache.verify_files(
        PRETRAINED, plan["manifest_hashes"]
    )

    weights, original_hash = download_weights()

    snapshot = s["local_tokenizer_snapshot"]

    tokenizer = load_tokenizer(snapshot)

    encoder = load_encoder(snapshot, weights)

    model_hash = bench.model_fingerprint(encoder)

    parameters = sum(
        p.numel() for p in encoder.parameters()
    )

    del encoder

    documents = {}

    for shard in (0, 1):

        for d in cache.load(
            PRETRAINED / f"manifest_{shard}.json"
        ):

            key = d["document_id"]

            a = inventory[key]

            assert key not in documents

            for field in (
                "source_sha256", "kind", "role"
            ):
                assert d[field] == a[field]

            assert d["tokens"] - 2 == (
                a["graphcodebert_content_tokens"]
            )

            d["tokens"] = a["codet5_content_tokens"] + 2

            d["window_count"] = a["codet5_windows"]

            d["expected_token_ids_sha256"] = (
                a["token_ids_sha256"]
            )

            assert 1 <= d["window_count"] <= MAX_WINDOWS

            documents[key] = d

    assert set(documents) == set(inventory)

    shards = [[], []]
    loads = [0, 0]

    for d in sorted(
        documents.values(),
        key=lambda r: (
            -r["window_count"],
            r["document_id"]
        )
    ):

        i = min(
            range(2),
            key=lambda k: (loads[k], k)
        )

        shards[i].append(d)

        loads[i] += d["window_count"]

    assert sum(loads) == 102750

    root.mkdir(parents=True, exist_ok=False)

    manifests = {}

    for i in (0, 1):

        path = root / f"manifest_{i}.json"

        cache.save(
            path,
            sorted(
                shards[i],
                key=lambda r: r["document_id"]
            )
        )

        manifests[path.name] = cache.file_hash(path)

    plan.update({
        "model": MODEL,
        "revision": REVISION,
        "safetensors_revision": SAFE_REVISION,
        "original_weight_file_sha256": original_hash,
        "safetensors_file_sha256": SAFE_SHA256,
        "local_weights": str(weights),
        "local_tokenizer_snapshot": snapshot,
        "model_state_sha256": model_hash,
        "tokenizer_backend_sha256": TOKENIZER_SHA256,
        "frozen_encoder_parameters": parameters,
        "manifest_hashes": manifests,
        "shard_documents": [len(x) for x in shards],
        "shard_windows": loads,
        "total_windows": sum(loads),
        "estimated_window_embedding_bytes":
            sum(loads) * 768 * 4,
        "maximum_document_windows": MAX_WINDOWS,
        "preparation_summary_sha256":
            cache.file_hash(PREPARATION / "summary.json"),
        "matched_pretrained_plan_sha256":
            old_summary["plan_sha256"],
        "test_encoding_allowed": False
    })

    cache.save(root / "plan.json", plan)

    print(json.dumps(plan, indent=2))

    print("[PASS] No pickle checkpoint loaded")
    print("[PASS] Matched alternative population")
    print("[PASS] Balanced dual-GPU workload")


def tokenize_documents(sample, tokenizer):

    documents = []
    windows = []

    for i, r in enumerate(sample):

        ids = tokenizer(
            r["text"],
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False
        )["input_ids"]

        assert len(ids) == r["tokens"] - 2

        digest = bench.sha(json.dumps(
            ids, separators=(",", ":")
        ).encode())

        start = len(windows)

        chunks = bench.split_tokens(ids, CAPACITY)

        for position, chunk in enumerate(chunks):

            wrapped = tokenizer.build_inputs_with_special_tokens(
                chunk
            )

            assert len(wrapped) == len(chunk) + 2
            assert len(wrapped) <= 512
            assert wrapped[1:-1] == chunk

            windows.append({
                "document_index": i,
                "position": position,
                "input_ids": wrapped,
                "content_tokens": len(chunk)
            })

        documents.append({
            "key": r["key"],
            "window_start": start,
            "window_end": len(windows),
            "window_count": len(chunks),
            "content_tokens": len(ids),
            "token_ids_sha256": digest
        })

    return documents, windows


def configure_worker(root):

    plan = cache.load(root / "plan.json")

    cache.MODEL_HASH = plan["model_state_sha256"]

    cache.TOKENIZER_HASH = TOKENIZER_SHA256

    cache.tokenize_sample = tokenize_documents

    tokenizer = load_tokenizer(
        plan["local_tokenizer_snapshot"]
    )

    def get_tokenizer(*args, **kwargs):
        return tokenizer

    def get_encoder(*args, **kwargs):

        model = load_encoder(
            plan["local_tokenizer_snapshot"],
            Path(plan["local_weights"])
        )

        assert bench.model_fingerprint(model) == (
            cache.MODEL_HASH
        )

        return model, {
            "missing_keys": [],
            "mismatched_keys": [],
            "error_msgs": []
        }

    cache.AutoTokenizer = SimpleNamespace(
        from_pretrained=get_tokenizer
    )

    cache.AutoModel = SimpleNamespace(
        from_pretrained=get_encoder
    )


def worker(root, shard):

    configure_worker(root)

    cache.worker(root, shard)


def validate(root):

    _, inventory = prep_inventory()

    plan = cache.load(root / "plan.json")

    cache.verify_files(root, plan["manifest_hashes"])

    assert plan["test_encoding_allowed"] is False

    assert cache.file_hash(
        PREPARATION / "summary.json"
    ) == plan["preparation_summary_sha256"]

    seen = set()
    kinds = Counter()
    reports = []

    for shard in (0, 1):

        dest = root / f"shard_{shard}"

        s = cache.load(dest / "summary.json")

        cache.verify_files(dest, s["file_hashes"])

        assert s["model_state_sha256"] == (
            plan["model_state_sha256"]
        )

        assert s["tokenizer_backend_sha256"] == (
            TOKENIZER_SHA256
        )

        assert s["test_encoded"] is False

        assert s["manifest_sha256"] == cache.file_hash(
            root / f"manifest_{shard}.json"
        )

        manifest = cache.load(
            root / f"manifest_{shard}.json"
        )

        docs = list(cache.rows(
            dest / "documents.jsonl"
        ))

        w = np.load(
            dest / "windows.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        offsets = np.load(
            dest / "document_offsets.npy",
            allow_pickle=False
        )

        counts = np.load(
            dest / "window_token_counts.npy",
            allow_pickle=False
        )

        assert w.shape == (
            plan["shard_windows"][shard], 768
        )

        assert w.dtype == np.float32

        assert len(docs) == len(manifest)
        assert len(offsets) == len(docs) + 1
        assert len(counts) == len(w)

        assert offsets[0] == 0
        assert offsets[-1] == len(w)
        assert np.all(np.diff(offsets) > 0)

        for start in range(0, len(w), 8192):

            assert np.isfinite(
                w[start:start+8192]
            ).all()

        for i, (d, expected) in enumerate(
            zip(docs, manifest)
        ):

            key = d["document_id"]

            assert key == expected["document_id"]

            assert key not in seen

            seen.add(key)

            ref = inventory[key]

            for field in (
                "role", "kind", "source_sha256"
            ):

                assert d[field] == ref[field]

            assert d["role"] != "test"

            assert d["token_ids_sha256"] == (
                ref["token_ids_sha256"]
            )

            a, b = map(int, offsets[i:i+2])

            assert d["window_start"] == a
            assert d["window_end"] == b

            assert b - a == ref["codet5_windows"]

            assert d["tokens"] == (
                ref["codet5_content_tokens"] + 2
            )

            assert int(counts[a:b].sum()) == (
                ref["codet5_content_tokens"]
            )

            assert np.all(counts[a:b] > 0)

            assert np.all(counts[a:b] <= CAPACITY)

            kinds[d["kind"]] += 1

        reports.append(s)

        print(
            "[PASS] Alternative token alignment, shard",
            shard
        )

    assert seen == set(inventory)

    assert sum(
        r["source_records_verified"]
        for r in reports
    ) == 62290

    assert sum(
        r["window_count"] for r in reports
    ) == 102750

    assert dict(kinds) == plan["document_kinds"]

    summary = {
        "cache_version": "1.0.0",
        "status": "verified_development_cache",
        "model": MODEL,
        "fold": 0,
        "document_count": len(seen),
        "document_kinds": dict(kinds),
        "window_count": 102750,
        "source_records_verified": 62290,
        "model_state_sha256": plan["model_state_sha256"],
        "tokenizer_backend_sha256": TOKENIZER_SHA256,
        "plan_sha256": cache.file_hash(root / "plan.json"),
        "maximum_document_windows": MAX_WINDOWS,
        "complete_token_coverage": True,
        "shards": reports,
        "test_encoded": False,
        "test_evaluated": False
    }

    cache.save(root / "summary.json", summary)

    print(json.dumps(summary, indent=2))

    print("[PASS] Complete alternative cache verified")
    print("[PASS] All audited token sequences reproduced")
    print("[PASS] No held-out test embeddings")


def load_alternative_data(root, device):

    _, inventory = prep_inventory()

    s = cache.load(root / "summary.json")
    plan = cache.load(root / "plan.json")

    assert s["status"] == "verified_development_cache"

    assert s["test_encoded"] is False

    assert cache.file_hash(root / "plan.json") == (
        s["plan_sha256"]
    )

    assert cache.file_hash(
        pilot.DATASET / "summary.json"
    ) == plan["dataset_summary_sha256"]

    features = np.zeros(
        (63986, MAX_WINDOWS, 768),
        dtype=np.float32
    )

    counts = np.zeros(
        (63986, MAX_WINDOWS),
        dtype=np.int32
    )

    lookup = {}
    roles = {}

    offset = 0

    for report in s["shards"]:

        dest = root / f"shard_{report['shard']}"

        cache.verify_files(dest, report["file_hashes"])

        w = np.load(
            dest / "windows.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        c = np.load(
            dest / "window_token_counts.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        for d in cache.rows(dest / "documents.jsonl"):

            key = d["document_id"]

            assert key not in lookup

            ref = inventory[key]

            assert d["role"] == ref["role"]

            assert d["token_ids_sha256"] == (
                ref["token_ids_sha256"]
            )

            a = d["window_start"]
            b = d["window_end"]

            n = b - a

            assert n == ref["codet5_windows"]
            assert 1 <= n <= MAX_WINDOWS

            features[offset, :n] = w[a:b]
            counts[offset, :n] = c[a:b]

            lookup[key] = offset
            roles[key] = d["role"]

            offset += 1

    assert offset == 63986

    assert set(lookup) == set(inventory)

    records = {
        "train": [],
        "validation": []
    }

    indices = {
        "train": [],
        "validation": []
    }

    pair_file = pilot.DATASET / "pairs_k1.jsonl"

    assert pilot.sha(pair_file) == (
        "6aca6c6b9d6d0cc014b030148ab26c6da"
        "988b32eeb8fa5152a78b1e467ba5ada"
    )

    skipped = 0
    used = set()

    for r in pilot.rows(pair_file):

        role = r["fold_roles"][0]

        if role == "test":
            skipped += 1
            continue

        keys = [
            "code:" + r["left_sha256"],
            "code:" + r["right_sha256"],
            "specification:" + r["specification_sha256"]
        ]

        assert all(
            roles[key] == role
            for key in keys
        )

        assert inventory[keys[0]][
            "graphcodebert_content_tokens"
        ] + 2 == r["left_tokens"]

        assert inventory[keys[1]][
            "graphcodebert_content_tokens"
        ] + 2 == r["right_tokens"]

        used.update(keys)

        records[role].append(r)

        indices[role].append([
            lookup[key] for key in keys
        ])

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

    print("[PASS] Alternative pair-to-cache alignment")
    print("[PASS] Identical development population")

    return x, c, arrays, records


def train(root, name):

    device = torch.device("cuda:0")

    assert torch.cuda.is_available()

    torch.backends.cuda.matmul.allow_tf32 = False

    pilot.MAX_WINDOWS = MAX_WINDOWS

    if name == "G-X22":

        pilot.CACHE = PRETRAINED

        data = pilot.load_data(device)

        encoder_label = "frozen_graphcodebert"

    else:

        pilot.CACHE = root

        data = load_alternative_data(
            root, device
        )

        encoder_label = "frozen_codet5p_220m"

    if name == "T-M1":

        pilot.CONFIGS[name] = (
            "first", False
        )

    else:

        pilot.CONFIGS[name] = (
            "cross_attention", True
        )

        pilot.PairwiseModel = cross.CrossAttentionModel

    output = root / "models"

    output.mkdir(exist_ok=True)

    pilot.train(name, output, device, data)

    path = output / name / "summary.json"

    report = pilot.load(path)

    report["encoder"] = encoder_label

    report["maximum_window_capacity"] = MAX_WINDOWS

    report["alternative_control_script_sha256"] = (
        pilot.sha(Path(__file__))
    )

    report["cross_attention_script_sha256"] = (
        pilot.sha(Path(cross.__file__))
    )

    pilot.save(path, report)

    print("[PASS] Backbone comparison model completed", name)


def compare(root):

    records = [
        r for r in pilot.rows(
            pilot.DATASET / "pairs_k1.jsonl"
        )
        if r["fold_roles"][0] == "validation"
    ]

    y = np.asarray([
        r["label"] for r in records
    ], dtype=int)

    components = [
        r["component_id"] for r in records
    ]

    conditions = {
        "TFIDF": diag.TFIDF,
        "G-M1": NEURAL / "M1",
        "G-X22": root / "models" / "G-X22",
        "T-M1": root / "models" / "T-M1",
        "T-X22": root / "models" / "T-X22"
    }

    predictions = {}
    reports = {}

    for name, path in conditions.items():

        p, s = diag.read_predictions(
            path, records
        )

        for filename, expected in s["file_hashes"].items():

            assert pilot.sha(
                path / filename
            ) == expected

        predictions[name] = p
        reports[name] = s

    contrasts = [
        ("T-M1", "G-M1"),
        ("T-X22", "G-X22"),
        ("T-X22", "TFIDF"),
        ("T-M1", "TFIDF")
    ]

    for a, b in contrasts[:2]:

        for field in (
            "seed",
            "fold",
            "reuse_limit",
            "aggregation",
            "specification",
            "trainable_parameters",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "early_stopping_patience",
            "training_pairs",
            "validation_pairs"
        ):

            assert reports[a][field] == reports[b][field], field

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

    report = {
        "purpose": "exploratory_backbone_comparison",
        "validation_pairs": len(y),
        "validation_components": n_components,
        "bootstrap_replicates":
            diag.BOOTSTRAP_REPLICATES,
        "metrics": metrics,
        "paired_contrasts": effects,
        "matched_prediction_head_parameters": True,
        "test_evaluated": False
    }

    pilot.save(root / "comparison.json", report)

    print("\n===== BACKBONE COMPARISON =====")

    for name, r in metrics.items():

        print(
            f"{name:12s} "
            f"Acc={r['accuracy']:.4f} "
            f"F1={r['macro_f1']:.4f} "
            f"AUC={r['roc_auc']:.4f}"
        )

    print("\n===== PAIRED CONTRASTS =====")

    print(json.dumps(effects, indent=2))

    print("[PASS] Matched prediction-head parameters")
    print("[PASS] All predictions independently reconciled")
    print("[PASS] No held-out test evaluation")
    print("Output:", root)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=(
            "prepare", "worker", "validate",
            "train", "compare"
        ),
        required=True
    )

    p.add_argument(
        "--output", type=Path, required=True
    )

    p.add_argument(
        "--shard", type=int, choices=(0, 1)
    )

    p.add_argument(
        "--model",
        choices=("T-M1", "T-X22", "G-X22")
    )

    a = p.parse_args()

    if a.stage == "prepare":
        prepare(a.output)

    elif a.stage == "worker":
        worker(a.output, a.shard)

    elif a.stage == "validate":
        validate(a.output)

    elif a.stage == "train":
        train(a.output, a.model)

    elif a.stage == "compare":
        compare(a.output)
