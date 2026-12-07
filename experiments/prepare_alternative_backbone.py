"""Matched-population preparation for CodeT5+."""
import os as _pairwise_os

import hashlib
import importlib.util
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer

from build_embedding_cache import (
    load, save, file_hash, verify_files
)

AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

CACHE = AUDIT / "embedding_cache_fold0_v1_20261204_161409"

SOURCES = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/data')
).resolve()

MODEL = "Salesforce/codet5p-220m"

WINDOW = 512


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run():

    summary = load(CACHE / "summary.json")
    plan = load(CACHE / "plan.json")

    assert summary["test_encoded"] is False
    assert summary["document_count"] == 63986

    assert file_hash(CACHE / "plan.json") == (
        summary["plan_sha256"]
    )

    verify_files(CACHE, plan["manifest_hashes"])

    print("[PASS] Original development population verified")

    info = HfApi().model_info(MODEL)

    revision = info.sha

    assert revision and len(revision) == 40

    available_files = [
        x.rfilename for x in info.siblings
    ]

    print("Checkpoint:", MODEL)
    print("Pinned revision:", revision)

    snapshot = snapshot_download(
        repo_id=MODEL,
        revision=revision,
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "spiece.model"
        ]
    )

    config = AutoConfig.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False
    )

    tokenizer = AutoTokenizer.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True
    )

    assert config.model_type == "t5"
    assert config.d_model == 768
    assert tokenizer.is_fast

    special = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    capacity = WINDOW - special

    assert 0 < capacity <= WINDOW

    print("Model type:", config.model_type)
    print("Hidden dimension:", config.d_model)
    print("Special tokens per window:", special)
    print("Content capacity:", capacity)

    fingerprint = sha(
        tokenizer.backend_tokenizer.to_str().encode()
    )

    documents = []

    counts = Counter()
    window_histogram = Counter()
    windows_by_kind = Counter()
    changed_lengths = 0
    above_old_budget = 0
    maximum_windows = 0

    original_windows = 0
    source_records = 0

    for shard in (0, 1):

        manifest = load(
            CACHE / f"manifest_{shard}.json"
        )

        for item in manifest:

            assert item["role"] in (
                "train", "validation"
            )

            if item["kind"] == "code":

                text = None

                for alias in item["aliases"]:

                    path = (
                        SOURCES / alias["source_path"]
                    ).resolve()

                    assert path.is_relative_to(SOURCES)

                    raw = path.read_bytes()

                    assert sha(raw) == (
                        alias["raw_sha256"]
                    )

                    code = raw.decode("utf-8").strip()

                    assert sha(code.encode()) == (
                        item["source_sha256"]
                    )

                    if text is None:
                        text = code
                    else:
                        assert code == text

                    source_records += 1

                assert text is not None

            else:

                text = item["text"]

                assert sha(text.encode()) == (
                    item["source_sha256"]
                )

            ids = tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
                verbose=False
            )["input_ids"]

            assert len(ids) > 0

            chunks = [
                ids[i:i+capacity]
                for i in range(0, len(ids), capacity)
            ]

            assert [
                t for chunk in chunks for t in chunk
            ] == ids

            for chunk in chunks:

                wrapped = tokenizer.build_inputs_with_special_tokens(
                    chunk
                )

                assert len(wrapped) == len(chunk) + special
                assert len(wrapped) <= WINDOW

            n = len(chunks)

            original_windows += item["window_count"]

            maximum_windows = max(
                maximum_windows, n
            )

            if len(ids) != item["tokens"] - 2:
                changed_lengths += 1

            if len(ids) + special > 8192:
                above_old_budget += 1

            counts[item["kind"]] += 1

            window_histogram[n] += 1

            windows_by_kind[item["kind"]] += n

            documents.append({
                "document_id": item["document_id"],
                "source_sha256": item["source_sha256"],
                "role": item["role"],
                "kind": item["kind"],
                "source_manifest_shard": shard,
                "graphcodebert_content_tokens":
                    item["tokens"] - 2,
                "codet5_content_tokens": len(ids),
                "graphcodebert_windows":
                    item["window_count"],
                "codet5_windows": n,
                "token_ids_sha256": sha(
                    json.dumps(
                        ids, separators=(",", ":")
                    ).encode()
                )
            })

            if len(documents) % 5000 == 0:

                print(
                    f"Tokenized {len(documents)}/63986",
                    flush=True
                )

    assert len(documents) == 63986

    assert len({
        r["document_id"] for r in documents
    }) == len(documents)

    assert counts == Counter({
        "code": 62263,
        "specification": 1723
    })

    assert source_records == 62290
    assert original_windows == 114195

    total_windows = sum(windows_by_kind.values())

    output.mkdir(parents=True, exist_ok=False)

    path = output / "documents.jsonl"

    with path.open("w", encoding="utf-8") as f:

        for r in documents:

            f.write(json.dumps(
                r, sort_keys=True
            ) + "\n")

    report = {
        "model": MODEL,
        "revision": revision,
        "local_tokenizer_snapshot": str(snapshot),
        "tokenizer_backend_sha256": fingerprint,
        "hidden_dimension": config.d_model,
        "window_length": WINDOW,
        "special_tokens_per_window": special,
        "content_capacity": capacity,
        "document_count": len(documents),
        "document_kinds": dict(counts),
        "source_records_verified": source_records,
        "graphcodebert_windows": original_windows,
        "codet5_windows": total_windows,
        "codet5_windows_by_kind": dict(windows_by_kind),
        "window_histogram": dict(window_histogram),
        "maximum_document_windows": maximum_windows,
        "documents_with_changed_token_counts":
            changed_lengths,
        "documents_over_8192_alternative_tokens":
            above_old_budget,
        "estimated_fp32_cache_mib":
            total_windows * 768 * 4 / 1024**2,
        "estimated_padded_gpu_cache_gib":
            len(documents) * maximum_windows * 768 * 4
            / 1024**3,
        "checkpoint_weight_files": [
            f for f in available_files
            if f.endswith((".bin", ".safetensors"))
        ],
        "population_changed": False,
        "truncated_tokens": 0,
        "weights_loaded": False,
        "test_encoded": False,
        "test_evaluated": False,
        "documents_sha256": file_hash(path)
    }

    save(output / "summary.json", report)

    print(json.dumps(report, indent=2))

    print("[PASS] Matched population preserved")
    print("[PASS] Alternative tokenizer coverage")
    print("[PASS] Source provenance reverified")
    print("[PASS] No checkpoint weights executed")
    print("[PASS] Test inputs excluded")

    print("Output:", output)


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output", type=Path, required=True
    )

    output = parser.parse_args().output

    run()
