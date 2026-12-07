"""Full-input frozen GraphCodeBERT encoder feasibility pilot."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers

from transformers import AutoTokenizer, AutoModel


MODEL = "microsoft/graphcodebert-base"
SEED = 2026
BUDGET = 8192
WINDOW = 512
BATCH_SIZES = (4, 8, 16, 32)

LANGUAGES = (
    "c", "cpp", "java",
    "javascript", "python", "ruby"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def rank(value):
    return sha(f"{SEED}:{value}".encode())


def band(n):

    if n <= 512:
        return "short"

    if n <= 2048:
        return "medium"

    if n <= 4096:
        return "long"

    return "very_long"


def split_tokens(ids, capacity):

    assert capacity > 0
    assert len(ids) > 0

    chunks = [
        ids[i:i + capacity]
        for i in range(0, len(ids), capacity)
    ]

    assert [
        token for chunk in chunks
        for token in chunk
    ] == ids

    assert all(
        0 < len(chunk) <= capacity
        for chunk in chunks
    )

    return chunks


def self_test():

    for n in (1, 509, 510, 511, 1020, 8190):

        tokens = list(range(n))

        chunks = split_tokens(tokens, 510)

        assert sum(map(len, chunks)) == n

        assert len(chunks) == (n + 509) // 510

    assert band(512) == "short"
    assert band(513) == "medium"
    assert band(8192) == "very_long"

    print("[PASS] Complete token coverage tests")
    print("[PASS] Window boundary tests")
    print("[PASS] Length-stratum tests")


def collect_sample(dataset, pool, sources):

    summary = load(dataset / "summary.json")

    assert summary["development_pilot_allowed"]
    assert summary["pairs_per_regime"] == 39050

    for name, expected in summary["file_hashes"].items():

        assert sha(
            (dataset / name).read_bytes()
        ) == expected, name

    pair_file = dataset / "pairs_k1.jsonl"

    assert sha(pair_file.read_bytes()) == (
        "6aca6c6b9d6d0cc014b030148ab26c6da"
        "988b32eeb8fa5152a78b1e467ba5ada"
    )

    pool_file = pool / "candidate_pool.jsonl"

    assert sha(pool_file.read_bytes()) == (
        "2ad9fb5a231039a409ccb4872eef43f93"
        "b5de378f8cd9bd9e805997f2eb5da42"
    )

    strata = defaultdict(dict)
    role_hashes = defaultdict(set)
    role_counts = Counter()
    training_problems = set()

    for r in rows(pair_file):

        role = r["fold_roles"][0]

        role_counts[role] += 1

        for side in ("left", "right"):

            h = r[side + "_sha256"]

            role_hashes[role].add(h)

            if role != "train":
                continue

            tokens = r[side + "_tokens"]

            key = (
                r["problem_id"],
                r["language"],
                r[side + "_id"]
            )

            item = {
                "key": key,
                "source_sha256": h,
                "tokens": tokens,
                "language": r["language"],
                "problem_id": r["problem_id"],
                "kind": "code"
            }

            strata[
                (r["language"], band(tokens))
            ].setdefault(h, item)

            training_problems.add(r["problem_id"])

    assert role_counts == Counter({
        "train": 24895,
        "validation": 6250,
        "test": 7905
    })

    assert not (
        role_hashes["train"]
        & role_hashes["validation"]
    )

    assert not (
        role_hashes["train"]
        & role_hashes["test"]
    )

    sampled = []

    # Up to four unique programs per language/length stratum.

    for stratum, items in sorted(strata.items()):

        selected = sorted(
            items.values(),
            key=lambda r: rank(r["source_sha256"])
        )[:4]

        sampled.extend(selected)

    required = {
        tuple(r["key"]) for r in sampled
    }

    metadata = {}

    for r in rows(pool_file):

        for x in r["accepted"] + r["wrong_answer"]:

            key = (
                r["problem_id"],
                r["language"],
                x["submission_id"]
            )

            if key not in required:
                continue

            assert key not in metadata

            metadata[key] = x

    assert set(metadata) == required

    root = sources.resolve()

    for r in sampled:

        key = tuple(r["key"])
        x = metadata[key]

        path = (root / x["source_path"]).resolve()

        assert path.is_relative_to(root)

        raw = path.read_bytes()

        assert sha(raw) == x["raw_sha256"]

        text = raw.decode("utf-8").strip()

        assert sha(text.encode()) == (
            x["code_sha256"]
        ) == r["source_sha256"]

        r["text"] = text

    # Sample specification texts from training problems.

    spec_lengths = {}

    for r in rows(dataset / "groups.jsonl"):

        pid = r["problem_id"]

        if pid not in training_problems:
            continue

        assert r["roles"][0] == "train"

        n = r["specification_tokens"]

        assert spec_lengths.setdefault(pid, n) == n

    spec_strata = defaultdict(list)

    for r in rows(dataset / "specifications.jsonl"):

        pid = r["problem_id"]

        if pid not in training_problems:
            continue

        assert sha(
            r["text"].encode()
        ) == r["text_sha256"]

        n = spec_lengths[pid]

        spec_strata[band(n)].append({
            "key": ("specification", pid),
            "problem_id": pid,
            "kind": "specification",
            "language": "text",
            "source_sha256": r["text_sha256"],
            "tokens": n,
            "text": r["text"]
        })

    for stratum, items in sorted(spec_strata.items()):

        sampled.extend(
            sorted(
                items,
                key=lambda r: rank(r["problem_id"])
            )[:4]
        )

    assert {
        r["language"] for r in sampled
        if r["kind"] == "code"
    } == set(LANGUAGES)

    assert any(
        r["tokens"] > 4096 for r in sampled
        if r["kind"] == "code"
    )

    print(
        "[PASS] Training-only benchmark selection",
        flush=True
    )

    print(
        "[PASS] Selected source hashes verified",
        flush=True
    )

    return sampled


def model_fingerprint(model):

    h = hashlib.sha256()

    for name, tensor in sorted(
        model.state_dict().items()
    ):

        array = tensor.detach().cpu().contiguous().numpy()

        metadata = json.dumps({
            "name": name,
            "shape": list(array.shape),
            "dtype": str(array.dtype)
        }, sort_keys=True).encode()

        h.update(len(metadata).to_bytes(8, "little"))
        h.update(metadata)
        h.update(array.tobytes())

    return h.hexdigest()


def tokenize_sample(sample, tokenizer):

    capacity = WINDOW - tokenizer.num_special_tokens_to_add(
        pair=False
    )

    assert capacity == 510
    assert tokenizer.model_max_length == WINDOW

    windows = []
    documents = []

    for i, r in enumerate(sample):

        ids = tokenizer(
            r["text"],
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False
        )["input_ids"]

        expected = len(
            tokenizer.build_inputs_with_special_tokens(ids)
        )

        assert expected == r["tokens"], (
            r["key"], expected, r["tokens"]
        )

        assert 0 < expected <= BUDGET

        chunks = split_tokens(ids, capacity)

        start = len(windows)

        for position, chunk in enumerate(chunks):

            encoded = tokenizer.build_inputs_with_special_tokens(
                chunk
            )

            # GraphCodeBERT uses the RoBERTa single-sequence
            # layout: BOS, content tokens, EOS.

            assert len(encoded) == len(chunk) + 2
            assert encoded[1:-1] == chunk
            assert encoded[0] == tokenizer.bos_token_id
            assert encoded[-1] == tokenizer.eos_token_id
            assert len(encoded) <= WINDOW

            windows.append({
                "document_index": i,
                "position": position,
                "input_ids": encoded,
                "content_tokens": len(chunk)
            })

        assert sum(
            w["content_tokens"]
            for w in windows[start:]
        ) == len(ids)

        documents.append({
            k: v for k, v in r.items()
            if k != "text"
        })

        documents[-1].update({
            "window_start": start,
            "window_end": len(windows),
            "content_tokens": len(ids),
            "window_count": len(chunks),
            "token_ids_sha256": sha(
                np.asarray(ids, dtype="<i4").tobytes()
            )
        })

    print(
        "[PASS] Original token counts reproduced",
        flush=True
    )

    print(
        "[PASS] No missing or truncated content tokens",
        flush=True
    )

    return documents, windows


@torch.inference_mode()
def encode_batch(model, batch, pad_id, device):

    width = max(
        len(w["input_ids"]) for w in batch
    )

    assert width <= WINDOW

    ids = torch.full(
        (len(batch), width),
        pad_id,
        dtype=torch.long
    )

    attention = torch.zeros_like(ids)
    content = torch.zeros_like(ids, dtype=torch.bool)

    for i, w in enumerate(batch):

        tokens = w["input_ids"]
        n = len(tokens)

        ids[i, :n] = torch.tensor(
            tokens, dtype=torch.long
        )

        attention[i, :n] = 1

        # Exclude BOS, EOS and padding from pooling.

        content[i, 1:n-1] = True

    assert content.sum().item() == sum(
        w["content_tokens"] for w in batch
    )

    ids = ids.to(device)
    attention = attention.to(device)
    content = content.to(device)

    hidden = model(
        input_ids=ids,
        attention_mask=attention,
        return_dict=True
    ).last_hidden_state

    assert hidden.dtype == torch.float32

    weights = content.unsqueeze(-1).float()

    pooled = (
        (hidden * weights).sum(dim=1)
        / weights.sum(dim=1)
    )

    result = pooled.cpu().numpy()

    assert result.shape == (len(batch), 768)
    assert np.isfinite(result).all()

    return result


def benchmark(model, windows, tokenizer, device, batch_size):

    torch.cuda.empty_cache()

    # Length sorting reduces unnecessary padding.
    # Outputs are restored to original document/window order.

    order = sorted(
        range(len(windows)),
        key=lambda i: (
            -len(windows[i]["input_ids"]), i
        )
    )

    warmup = [
        windows[i] for i in order[:batch_size]
    ]

    encode_batch(
        model, warmup,
        tokenizer.pad_token_id, device
    )

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()

    result = np.empty(
        (len(windows), 768),
        dtype=np.float32
    )

    padded_tokens = 0

    for offset in range(0, len(order), batch_size):

        indices = order[offset:offset + batch_size]

        batch = [windows[i] for i in indices]

        result[indices] = encode_batch(
            model,
            batch,
            tokenizer.pad_token_id,
            device
        )

        padded_tokens += len(batch) * max(
            len(w["input_ids"]) for w in batch
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - started

    assert np.isfinite(result).all()

    report = {
        "batch_size": batch_size,
        "windows": len(windows),
        "elapsed_seconds": elapsed,
        "windows_per_second":
            len(windows) / elapsed,
        "content_tokens_per_second":
            sum(w["content_tokens"] for w in windows)
            / elapsed,
        "padded_input_tokens": padded_tokens,
        "peak_allocated_mib":
            torch.cuda.max_memory_allocated(device)
            / 1024**2,
        "peak_reserved_mib":
            torch.cuda.max_memory_reserved(device)
            / 1024**2
    }

    return result, report


def run(dataset, pool, sources, output):

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    props = torch.cuda.get_device_properties(device)

    print("GPU:", props.name)
    print("Compute capability:", props.major, props.minor)

    torch.manual_seed(SEED)

    torch.backends.cuda.matmul.allow_tf32 = False

    sample = collect_sample(
        dataset, pool, sources
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True,
        use_fast=True
    )

    model, loading = AutoModel.from_pretrained(
        MODEL,
        local_files_only=True,
        add_pooling_layer=False,
        torch_dtype=torch.float32,
        output_loading_info=True
    )

    assert not loading["missing_keys"], loading
    assert not loading["mismatched_keys"], loading
    assert not loading["error_msgs"], loading

    assert model.config.hidden_size == 768

    weights_digest = model_fingerprint(model)

    tokenizer_digest = sha(
        tokenizer.backend_tokenizer.to_str().encode()
    )

    model.requires_grad_(False)
    model.eval()
    model.to(device)

    assert all(
        not p.requires_grad for p in model.parameters()
    )

    documents, windows = tokenize_sample(
        sample, tokenizer
    )

    print("Sample documents:", len(documents))
    print("Windows:", len(windows))

    print(
        "Content tokens:",
        sum(w["content_tokens"] for w in windows)
    )

    reports = []
    reference = None
    best = None
    best_report = None

    for batch_size in BATCH_SIZES:

        print(
            f"\n===== FP32 batch size {batch_size} =====",
            flush=True
        )

        try:

            result, report = benchmark(
                model, windows,
                tokenizer, device, batch_size
            )

        except torch.cuda.OutOfMemoryError:

            torch.cuda.empty_cache()

            reports.append({
                "batch_size": batch_size,
                "status": "out_of_memory"
            })

            print("[REVIEW] Batch exceeded GPU memory")

            continue

        if reference is None:
            reference = result.copy()

        a = reference.astype(np.float64)
        b = result.astype(np.float64)

        denom = (
            np.linalg.norm(a, axis=1)
            * np.linalg.norm(b, axis=1)
        )

        assert np.all(denom > 0)

        cosine = (a * b).sum(axis=1) / denom

        report["maximum_absolute_difference"] = float(
            np.max(np.abs(a - b))
        )

        report["minimum_cosine_similarity"] = float(
            cosine.min()
        )

        report["numerical_consistency_pass"] = (
            report["maximum_absolute_difference"] <= 1e-3
            and report["minimum_cosine_similarity"] >= 0.99999
        )

        report["memory_headroom_pass"] = (
            report["peak_reserved_mib"]
            <= 0.80 * props.total_memory / 1024**2
        )

        report["status"] = "completed"

        reports.append(report)

        print(json.dumps(report, indent=2))

        if (
            report["numerical_consistency_pass"]
            and report["memory_headroom_pass"]
            and (
                best_report is None
                or report["windows_per_second"]
                > best_report["windows_per_second"]
            )
        ):

            best = result.copy()
            best_report = report

    assert best is not None, (
        "No batch size passed feasibility checks"
    )

    output.mkdir(parents=True, exist_ok=False)

    offsets = np.asarray(
        [d["window_start"] for d in documents]
        + [len(windows)],
        dtype=np.int64
    )

    counts = np.asarray([
        w["content_tokens"] for w in windows
    ], dtype=np.int32)

    # Preserve ordered window embeddings.
    # Also construct a simple weighted-mean control.

    pooled = np.stack([

        np.average(
            best[offsets[i]:offsets[i+1]],
            axis=0,
            weights=counts[offsets[i]:offsets[i+1]]
        )

        for i in range(len(documents))

    ]).astype(np.float32)

    assert pooled.shape == (len(documents), 768)

    np.savez(
        output / "sample_embeddings.npz",
        window_embeddings=best,
        document_offsets=offsets,
        window_token_counts=counts,
        weighted_mean_embeddings=pooled
    )

    (output / "sample_documents.json").write_text(
        json.dumps(
            documents, indent=2, sort_keys=True
        ) + "\n"
    )

    report = {
        "version": "1.0.0",
        "purpose": "training_only_gpu_feasibility",
        "model": MODEL,
        "model_state_sha256": weights_digest,
        "tokenizer_backend_sha256": tokenizer_digest,
        "dataset_summary_sha256": sha(
            (dataset / "summary.json").read_bytes()
        ),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": props.name,
        "gpu_total_mib": props.total_memory / 1024**2,
        "seed": SEED,
        "precision": "float32",
        "fold": 0,
        "data_role": "train",
        "reuse_limit": 1,
        "encoder_frozen": True,
        "pooler_disabled": True,
        "ignored_checkpoint_keys":
            loading["unexpected_keys"],
        "document_count": len(documents),
        "document_kinds": dict(Counter(
            d["kind"] for d in documents
        )),
        "window_count": len(windows),
        "content_tokens": int(counts.sum()),
        "maximum_document_windows": max(
            d["window_count"] for d in documents
        ),
        "embedding_dimension": 768,
        "window_content_capacity": 510,
        "truncated_content_tokens": 0,
        "benchmark_results": reports,
        "recommended_batch_size":
            best_report["batch_size"],
        "recommended_windows_per_second":
            best_report["windows_per_second"],
        "validation_encoded": False,
        "test_encoded": False,
        "test_evaluated": False,
        "file_hashes": {
            p.name: sha(p.read_bytes())
            for p in sorted(output.iterdir())
            if p.is_file()
        }
    }

    (output / "summary.json").write_text(
        json.dumps(
            report, indent=2, sort_keys=True
        ) + "\n"
    )

    print("\n===== GPU FEASIBILITY REPORT =====")

    print(json.dumps(report, indent=2))

    print("[PASS] Frozen encoder loaded")
    print("[PASS] Full sampled input coverage")
    print("[PASS] Finite FP32 embeddings")
    print("[PASS] Feasible batch size identified")
    print("[PASS] Ordered window embeddings preserved")
    print("[PASS] Validation and test inputs not encoded")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in (
        "dataset", "pool",
        "sources", "output"
    ):
        p.add_argument("--" + name, type=Path)

    p.add_argument("--self-test", action="store_true")

    a = p.parse_args()

    self_test()

    if not a.self_test:

        args = vars(a)
        args.pop("self_test")

        if any(v is None for v in args.values()):
            p.error("All input and output paths required")

        run(**args)
