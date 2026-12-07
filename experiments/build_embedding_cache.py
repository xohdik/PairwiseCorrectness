"""Verified dual-GPU frozen embedding extraction."""
import os as _pairwise_os

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from transformers import AutoTokenizer, AutoModel

from benchmark_chunk_encoder import (
    MODEL, sha, load, rows,
    model_fingerprint,
    tokenize_sample,
    encode_batch
)

AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

DATASET = AUDIT / "primary_cohort_v1_20261204_154801"

POOL = AUDIT / "candidate_pool_20261203_191052"

PILOT = AUDIT / "chunk_encoder_pilot_20261204_160416"

SOURCES = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/data')
).resolve()

MODEL_HASH = (
    "bf3aa1f2d0a0d34dbbc169a95857e0bd"
    "752d14c7c69f254f1caa78d659973ce4"
)

TOKENIZER_HASH = (
    "20306cc7e6234a067fed0f6ca8da3c531"
    "1a023dd72c34378a500c69ed4a48e2f"
)

BATCH = 4
CAPACITY = 510
DIMENSION = 768


def file_hash(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(8 * 1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def save(path, value):

    path.write_text(
        json.dumps(
            value, sort_keys=True, indent=2,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )


def window_count(n):

    assert 2 < n <= 8192

    return (n - 2 + CAPACITY - 1) // CAPACITY


def verify_files(root, hashes):

    for name, expected in hashes.items():

        assert file_hash(
            root / name
        ) == expected, name


def self_test():

    for n, expected in (
        (3, 1), (512, 1), (513, 2),
        (1022, 2), (8192, 17)
    ):

        assert window_count(n) == expected

    print("[PASS] Window-count calculations")


def prepare(output):

    s = load(DATASET / "summary.json")
    p = load(PILOT / "summary.json")

    assert s["development_pilot_allowed"]

    verify_files(DATASET, s["file_hashes"])
    verify_files(PILOT, p["file_hashes"])

    assert p["model_state_sha256"] == MODEL_HASH

    assert p["tokenizer_backend_sha256"] == TOKENIZER_HASH

    assert p["recommended_batch_size"] == BATCH

    assert file_hash(DATASET / "summary.json") == \
        p["dataset_summary_sha256"]

    pair_file = DATASET / "pairs_k1.jsonl"

    required = {}
    documents = {}
    roles = Counter()
    problem_roles = {}

    for r in rows(pair_file):

        role = r["fold_roles"][0]

        roles[role] += 1

        if role == "test":
            continue

        assert role in ("train", "validation")

        pid = r["problem_id"]

        assert problem_roles.setdefault(
            pid, role
        ) == role

        for side in ("left", "right"):

            key = (
                pid,
                r["language"],
                r[side + "_id"]
            )

            h = r[side + "_sha256"]
            n = r[side + "_tokens"]

            assert key not in required

            required[key] = h

            doc_id = "code:" + h

            entry = documents.setdefault(doc_id, {
                "kind": "code",
                "source_sha256": h,
                "tokens": n,
                "role": role,
                "aliases": []
            })

            assert entry["tokens"] == n
            assert entry["role"] == role

    assert roles == Counter({
        "train": 24895,
        "validation": 6250,
        "test": 7905
    })

    assert len(required) == 62290
    assert len(documents) == 62263

    # Verify every required submission's provenance.

    pool_file = POOL / "candidate_pool.jsonl"

    assert file_hash(pool_file) == (
        "2ad9fb5a231039a409ccb4872eef43f93"
        "b5de378f8cd9bd9e805997f2eb5da42"
    )

    seen = set()

    for r in rows(pool_file):

        for item in (
            r["accepted"] + r["wrong_answer"]
        ):

            key = (
                r["problem_id"],
                r["language"],
                item["submission_id"]
            )

            if key not in required:
                continue

            assert key not in seen
            seen.add(key)

            h = required[key]

            assert item["code_sha256"] == h

            documents["code:" + h]["aliases"].append({
                "key": list(key),
                "source_path": item["source_path"],
                "raw_sha256": item["raw_sha256"]
            })

    assert seen == set(required)

    # Specification token counts.

    spec_lengths = {}

    for g in rows(DATASET / "groups.jsonl"):

        pid = g["problem_id"]

        if pid not in problem_roles:
            continue

        assert g["roles"][0] == problem_roles[pid]

        n = g["specification_tokens"]

        assert spec_lengths.setdefault(pid, n) == n

    seen_specs = set()
    spec_keys = {}

    for r in rows(DATASET / "specifications.jsonl"):

        pid = r["problem_id"]

        if pid not in problem_roles:
            continue

        assert pid not in seen_specs
        seen_specs.add(pid)

        text = r["text"]
        h = r["text_sha256"]

        assert sha(text.encode()) == h

        entry = documents.setdefault("specification:" + h, {
            "kind": "specification",
            "source_sha256": h,
            "tokens": spec_lengths[pid],
            "role": problem_roles[pid],
            "text": text,
            "problem_ids": []
        })

        assert entry["role"] == problem_roles[pid]
        assert entry["text"] == text
        assert entry["tokens"] == spec_lengths[pid]

        entry["problem_ids"].append(pid)
        spec_keys[pid] = h

    assert seen_specs == set(problem_roles)

    # Ensure the same cache supports every reuse regime.

    for k in (1, 2, 3, 5):

        counts = Counter()

        for r in rows(DATASET / f"pairs_k{k}.jsonl"):

            role = r["fold_roles"][0]

            counts[role] += 1

            if role == "test":
                continue

            pid = r["problem_id"]

            assert spec_keys[pid] == \
                r["specification_sha256"]

            for side in ("left", "right"):

                key = (
                    pid,
                    r["language"],
                    r[side + "_id"]
                )

                h = r[side + "_sha256"]

                assert required[key] == h

                entry = documents["code:" + h]

                assert entry["role"] == role
                assert entry["tokens"] == \
                    r[side + "_tokens"]

        assert counts == roles

    # Largest-first greedy workload allocation.
    # Balance the estimated number of encoding windows.

    loads = [0, 0]
    shards = [[], []]

    order = sorted(
        documents,
        key=lambda key: (
            -window_count(documents[key]["tokens"]),
            key
        )
    )

    for key in order:

        item = documents[key]

        item["document_id"] = key
        item["window_count"] = window_count(item["tokens"])

        shard = min(
            range(2),
            key=lambda i: (loads[i], i)
        )

        shards[shard].append(item)

        loads[shard] += item["window_count"]

    output.mkdir(parents=True, exist_ok=False)

    manifests = {}

    for i in range(2):

        path = output / f"manifest_{i}.json"

        save(path, sorted(
            shards[i],
            key=lambda r: r["document_id"]
        ))

        manifests[path.name] = file_hash(path)

    report = {
        "dataset_summary_sha256":
            file_hash(DATASET / "summary.json"),
        "model_state_sha256": MODEL_HASH,
        "tokenizer_backend_sha256": TOKENIZER_HASH,
        "batch_size": BATCH,
        "fold": 0,
        "roles": dict(roles),
        "source_records": len(required),
        "document_count": len(documents),
        "document_kinds": dict(Counter(
            d["kind"] for d in documents.values()
        )),
        "specification_problems": len(seen_specs),
        "shard_documents": [len(x) for x in shards],
        "shard_windows": loads,
        "total_windows": sum(loads),
        "estimated_window_embedding_bytes":
            sum(loads) * DIMENSION * 4,
        "test_encoding_allowed": False,
        "manifest_hashes": manifests
    }

    save(output / "plan.json", report)

    print(json.dumps(report, indent=2))

    print("[PASS] All reuse regimes covered")
    print("[PASS] Training and validation inventory")
    print("[PASS] Test documents excluded")
    print("[PASS] Deterministic dual-GPU workload")


def worker(output, shard):

    plan = load(output / "plan.json")

    verify_files(output, plan["manifest_hashes"])

    manifest = load(
        output / f"manifest_{shard}.json"
    )

    dest = output / f"shard_{shard}"

    dest.mkdir(exist_ok=False)

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_tf32 = False

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True,
        use_fast=True
    )

    assert sha(
        tokenizer.backend_tokenizer.to_str().encode()
    ) == TOKENIZER_HASH

    model, info = AutoModel.from_pretrained(
        MODEL,
        local_files_only=True,
        add_pooling_layer=False,
        torch_dtype=torch.float32,
        output_loading_info=True
    )

    assert not info["missing_keys"]
    assert not info["mismatched_keys"]
    assert not info["error_msgs"]

    assert model_fingerprint(model) == MODEL_HASH

    model.requires_grad_(False)
    model.eval()
    model.to(device)

    print(
        f"[PASS] Shard {shard}: model and tokenizer verified",
        flush=True
    )

    total_windows = plan["shard_windows"][shard]

    embeddings = np.lib.format.open_memmap(
        dest / "windows.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_windows, DIMENSION)
    )

    counts = np.lib.format.open_memmap(
        dest / "window_token_counts.npy",
        mode="w+",
        dtype=np.int32,
        shape=(total_windows,)
    )

    offsets = np.asarray(
        [0] + list(np.cumsum([
            d["window_count"] for d in manifest
        ])),
        dtype=np.int64
    )

    assert offsets[-1] == total_windows

    np.save(dest / "document_offsets.npy", offsets)

    source_records = 0
    completed_windows = 0
    started = time.perf_counter()

    torch.cuda.reset_peak_memory_stats(device)

    with (dest / "documents.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for block_start in range(
            0, len(manifest), 256
        ):

            block = manifest[
                block_start:block_start + 256
            ]

            sample = []

            for item in block:

                assert item["role"] != "test"

                if item["kind"] == "code":

                    text = None

                    for alias in item["aliases"]:

                        path = (
                            SOURCES / alias["source_path"]
                        ).resolve()

                        assert path.is_relative_to(SOURCES)

                        raw = path.read_bytes()

                        assert sha(raw) == \
                            alias["raw_sha256"], path

                        code = raw.decode("utf-8").strip()

                        assert sha(code.encode()) == \
                            item["source_sha256"]

                        if text is None:
                            text = code
                        else:
                            assert text == code

                        source_records += 1

                    assert text is not None

                else:

                    text = item["text"]

                    assert sha(text.encode()) == \
                        item["source_sha256"]

                sample.append({
                    "key": item["document_id"],
                    "kind": item["kind"],
                    "source_sha256": item["source_sha256"],
                    "tokens": item["tokens"],
                    "text": text
                })

            docs, windows = tokenize_sample(
                sample, tokenizer
            )

            base = int(offsets[block_start])

            order = sorted(
                range(len(windows)),
                key=lambda i: (
                    -len(windows[i]["input_ids"]), i
                )
            )

            for start in range(0, len(order), BATCH):

                indices = order[start:start + BATCH]

                batch = [windows[i] for i in indices]

                values = encode_batch(
                    model, batch,
                    tokenizer.pad_token_id, device
                )

                positions = base + np.asarray(indices)

                embeddings[positions] = values

                counts[positions] = [
                    w["content_tokens"] for w in batch
                ]

            for i, (doc, item) in enumerate(
                zip(docs, block)
            ):

                j = block_start + i

                a = int(offsets[j])
                b = int(offsets[j + 1])

                assert base + doc["window_start"] == a
                assert base + doc["window_end"] == b

                assert b - a == item["window_count"]

                assert int(counts[a:b].sum()) == \
                    item["tokens"] - 2

                record = {
                    "document_id": item["document_id"],
                    "source_sha256": item["source_sha256"],
                    "kind": item["kind"],
                    "role": item["role"],
                    "tokens": item["tokens"],
                    "window_start": a,
                    "window_end": b,
                    "token_ids_sha256":
                        doc["token_ids_sha256"]
                }

                f.write(json.dumps(
                    record, sort_keys=True
                ) + "\n")

            completed_windows += len(windows)

            embeddings.flush()
            counts.flush()
            f.flush()

            elapsed = time.perf_counter() - started

            print(
                f"Shard {shard}: "
                f"{min(block_start+256,len(manifest))}/"
                f"{len(manifest)} documents; "
                f"{completed_windows}/{total_windows} windows; "
                f"{completed_windows/max(elapsed,1e-9):.2f} "
                "windows/s",
                flush=True
            )

    torch.cuda.synchronize()

    assert completed_windows == total_windows

    report = {
        "shard": shard,
        "gpu": torch.cuda.get_device_name(device),
        "document_count": len(manifest),
        "window_count": total_windows,
        "source_records_verified": source_records,
        "model_state_sha256": MODEL_HASH,
        "tokenizer_backend_sha256": TOKENIZER_HASH,
        "manifest_sha256": file_hash(
            output / f"manifest_{shard}.json"
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_reserved_mib":
            torch.cuda.max_memory_reserved(device) / 1024**2,
        "precision": "float32",
        "test_encoded": False,
        "file_hashes": {
            p.name: file_hash(p)
            for p in sorted(dest.iterdir())
            if p.is_file()
        }
    }

    save(dest / "summary.json", report)

    print("[PASS] Shard completed", shard, flush=True)


def validate(output):

    plan = load(output / "plan.json")

    verify_files(output, plan["manifest_hashes"])

    ids = set()
    sources_verified = 0
    total_windows = 0
    kinds = Counter()
    shard_reports = []

    pilot_docs = load(PILOT / "sample_documents.json")

    with np.load(
        PILOT / "sample_embeddings.npz",
        allow_pickle=False
    ) as data:

        pilot_windows = data["window_embeddings"]

    references = {
        d["kind"] + ":" + d["source_sha256"]: d
        for d in pilot_docs
    }

    reproduced = set()
    maximum_difference = 0.0

    for shard in range(2):

        dest = output / f"shard_{shard}"

        report = load(dest / "summary.json")

        verify_files(dest, report["file_hashes"])

        assert report["model_state_sha256"] == MODEL_HASH

        assert report["tokenizer_backend_sha256"] == \
            TOKENIZER_HASH

        assert report["test_encoded"] is False

        assert report["manifest_sha256"] == file_hash(
            output / f"manifest_{shard}.json"
        )

        manifest = load(
            output / f"manifest_{shard}.json"
        )

        docs = list(rows(dest / "documents.jsonl"))

        w = np.load(dest / "windows.npy", mmap_mode="r")

        offsets = np.load(
            dest / "document_offsets.npy",
            allow_pickle=False
        )

        counts = np.load(
            dest / "window_token_counts.npy",
            mmap_mode="r"
        )

        assert w.dtype == np.float32

        assert w.shape == (
            plan["shard_windows"][shard], DIMENSION
        )

        assert len(docs) == len(manifest)

        assert len(offsets) == len(docs) + 1
        assert offsets[0] == 0
        assert offsets[-1] == len(w)
        assert len(counts) == len(w)

        for start in range(0, len(w), 8192):

            assert np.isfinite(
                w[start:start+8192]
            ).all()

        for i, (d, expected) in enumerate(
            zip(docs, manifest)
        ):

            key = d["document_id"]

            assert key == expected["document_id"]
            assert key not in ids
            ids.add(key)

            assert d["role"] == expected["role"]
            assert d["role"] in ("train", "validation")

            a, b = map(int, offsets[i:i+2])

            assert d["window_start"] == a
            assert d["window_end"] == b

            assert b - a == expected["window_count"]

            assert d["tokens"] == expected["tokens"]

            assert np.all(counts[a:b] > 0)
            assert np.all(counts[a:b] <= CAPACITY)

            assert int(counts[a:b].sum()) == \
                d["tokens"] - 2

            kinds[d["kind"]] += 1

            # Compare production embeddings against
            # the previously validated benchmark sample.

            if key in references:

                ref = references[key]

                assert d["token_ids_sha256"] == \
                    ref["token_ids_sha256"]

                ref_w = pilot_windows[
                    ref["window_start"]:ref["window_end"]
                ]

                assert ref_w.shape == w[a:b].shape

                difference = float(np.max(
                    np.abs(ref_w - w[a:b])
                ))

                assert difference <= 1e-3

                maximum_difference = max(
                    maximum_difference, difference
                )

                reproduced.add(key)

        sources_verified += report["source_records_verified"]
        total_windows += len(w)
        shard_reports.append(report)

        print("[PASS] Verified shard", shard)

    assert len(ids) == plan["document_count"]

    assert sources_verified == plan["source_records"]
    assert total_windows == plan["total_windows"]
    assert dict(kinds) == plan["document_kinds"]
    assert reproduced == set(references)

    report = {
        "cache_version": "1.0.0",
        "status": "verified_development_cache",
        "fold": 0,
        "roles_encoded": ["train", "validation"],
        "document_count": len(ids),
        "document_kinds": dict(kinds),
        "window_count": total_windows,
        "source_records_verified": sources_verified,
        "benchmark_documents_reproduced": len(reproduced),
        "maximum_benchmark_embedding_difference":
            maximum_difference,
        "model_state_sha256": MODEL_HASH,
        "tokenizer_backend_sha256": TOKENIZER_HASH,
        "plan_sha256": file_hash(output / "plan.json"),
        "shards": shard_reports,
        "complete_token_coverage": True,
        "test_encoded": False,
        "test_evaluated": False
    }

    save(output / "summary.json", report)

    print(json.dumps(report, indent=2))

    print("[PASS] Both GPU shards reconciled")
    print("[PASS] Every expected document represented")
    print("[PASS] All benchmark embeddings reproduced")
    print("[PASS] Complete token coverage")
    print("[PASS] No test embeddings generated")


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=("prepare", "worker", "validate")
    )

    p.add_argument("--output", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1))
    p.add_argument("--self-test", action="store_true")

    a = p.parse_args()

    if a.self_test:

        self_test()

    elif a.stage == "prepare":

        prepare(a.output)

    elif a.stage == "worker":

        assert a.shard is not None
        worker(a.output, a.shard)

    elif a.stage == "validate":

        validate(a.output)

    else:

        p.error("Specify a stage or --self-test")
