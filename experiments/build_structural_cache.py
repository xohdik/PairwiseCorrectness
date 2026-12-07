"""Full-input contextual token-block graphs with AST-derived edges."""
import os as _pairwise_os

import argparse
import hashlib
import json
import random
import sys
import time

from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

import benchmark_chunk_encoder as bench
import build_embedding_cache as cache

sys.path.insert(
    0, (str(Path(__file__).resolve().parents[1] / "dependencies/historical_parser"))
)

from parser_utils import get_parser


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

ORIGINAL = (
    AUDIT / "embedding_cache_fold0_v1_20261204_161409"
)

PARSER_AUDIT = (
    AUDIT / "graph_parser_audit_20261205_190118"
)

SOURCES = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/data')
).resolve()

BLOCK = 15
WINDOW = 510
DIM = 768
BATCH = 4
REWIRE_SEED = 2026


def digest(data):
    return hashlib.sha256(data).hexdigest()


def num_blocks(n):
    return (n + BLOCK - 1) // BLOCK


def byte_offsets(text, offsets):

    boundaries = [0]

    for char in text:
        boundaries.append(
            boundaries[-1] + len(char.encode("utf-8"))
        )

    result = []

    for a, b in offsets:

        assert 0 <= a <= b <= len(text)

        result.append(
            (boundaries[a], boundaries[b])
        )

    return result


def make_anchor(offsets):

    spans = sorted(
        (a, b, i)
        for i, (a, b) in enumerate(offsets)
        if a < b
    )

    maximum_ends = []
    running = -1

    for a, b, i in spans:

        running = max(running, b)
        maximum_ends.append(running)

    def anchor(start, end):

        if start >= end:
            return None

        j = bisect_right(
            maximum_ends, start
        )

        if j == len(spans):
            return None

        a, b, i = spans[j]

        if a >= end:
            return None

        assert b > start

        return i // BLOCK

    return anchor


def ast_edges(tree, offsets):

    anchor = make_anchor(offsets)

    stack = [tree.root_node]

    edges = set()
    stats = Counter()

    while stack:

        node = stack.pop()

        children = node.named_children

        stack.extend(children)

        a = anchor(
            node.start_byte,
            node.end_byte
        )

        for child in children:

            stats["named_tree_edges"] += 1

            b = anchor(
                child.start_byte,
                child.end_byte
            )

            if a is None or b is None:

                stats["unmapped"] += 1
                continue

            if a == b:

                stats["within_block"] += 1
                continue

            if abs(a - b) == 1:

                stats["already_sequential"] += 1
                continue

            edge = tuple(sorted((a, b)))

            if edge in edges:

                stats["duplicate_projection"] += 1

            else:

                edges.add(edge)

    stats["unique_nonlocal_edges"] = len(edges)

    assert stats["named_tree_edges"] == sum(
        stats[k] for k in (
            "unmapped",
            "within_block",
            "already_sequential",
            "duplicate_projection",
            "unique_nonlocal_edges"
        )
    )

    return sorted(edges), dict(stats)


def degrees(edges):

    degree = Counter()

    for a, b in edges:

        degree[a] += 1
        degree[b] += 1

    return degree


def edge(a, b):
    return tuple(sorted((a, b)))


def rewire(edges, key):

    original = set(edges)

    current = list(sorted(original))
    active = set(current)

    seed = int(digest(
        f"{REWIRE_SEED}:{key}".encode()
    )[:16], 16)

    rng = random.Random(seed)

    accepted = 0

    if len(current) >= 2:

        for _ in range(10 * len(current)):

            i, j = rng.sample(
                range(len(current)), 2
            )

            a, b = current[i]
            c, d = current[j]

            if rng.random() < 0.5:
                c, d = d, c

            if len({a, b, c, d}) != 4:
                continue

            p = edge(a, c)
            q = edge(b, d)

            # Do not introduce sequential or self edges.
            if (
                abs(p[0] - p[1]) <= 1
                or abs(q[0] - q[1]) <= 1
            ):
                continue

            if p in active or q in active:
                continue

            active.remove(current[i])
            active.remove(current[j])

            active.add(p)
            active.add(q)

            current[i], current[j] = p, q

            accepted += 1

            if accepted >= 3 * len(current):
                break

    assert len(active) == len(original)

    assert degrees(active) == degrees(original)

    return sorted(active), {
        "accepted_swaps": accepted,
        "original_edges": len(original),
        "changed_edges": len(original - active)
    }


def self_test():

    text = "aé中"

    assert byte_offsets(
        text, [(0, 1), (1, 2), (2, 3)]
    ) == [(0, 1), (1, 3), (3, 6)]

    anchor = make_anchor([
        (0, 1), (1, 3), (1, 3), (3, 6)
    ])

    assert anchor(1, 3) == 0
    assert anchor(6, 7) is None

    original = [
        (0, 3), (1, 5), (2, 7), (4, 8)
    ]

    a, report = rewire(original, "test")

    b, _ = rewire(original, "test")

    assert a == b

    assert degrees(a) == degrees(original)

    assert all(
        abs(x - y) > 1 for x, y in a
    )

    assert num_blocks(510) == 34
    assert num_blocks(511) == 35

    print("[PASS] UTF-8 offset alignment tests")
    print("[PASS] Degree-preserving rewiring tests")
    print("[PASS] Complete token-block coverage tests")


def load_parser_inventory():

    s = cache.load(
        PARSER_AUDIT / "summary.json"
    )

    path = PARSER_AUDIT / "parser_records.jsonl"

    assert cache.file_hash(path) == (
        s["records_sha256"]
    )

    records = {}

    for r in cache.rows(path):

        key = (
            r["problem_id"],
            r["language"],
            r["submission_id"]
        )

        assert key not in records

        records[key] = r

    assert len(records) == 62290

    return records


def read_source(item, parser_records):

    text = None
    language = None
    error = None

    for alias in item["aliases"]:

        key = tuple(alias["key"])

        record = parser_records[key]

        path = (
            SOURCES / alias["source_path"]
        ).resolve()

        assert path.is_relative_to(SOURCES)

        raw = path.read_bytes()

        assert digest(raw) == (
            alias["raw_sha256"]
        ) == record["raw_sha256"]

        code = raw.decode("utf-8").strip()

        assert digest(code.encode()) == (
            item["source_sha256"]
        ) == record["source_sha256"]

        assert item["role"] == record["role"]

        if text is None:

            text = code
            language = key[1]

            error = record[
                "canonical_parse"
            ]["has_error"]

        else:

            assert code == text
            assert language == key[1]

            assert error == record[
                "canonical_parse"
            ]["has_error"]

    assert text is not None

    return text, language, error


@torch.inference_mode()
def encode_blocks(model, batch, pad_id, device):

    width = max(
        len(t["ids"]) for t in batch
    )

    input_ids = torch.full(
        (len(batch), width),
        pad_id,
        dtype=torch.long
    )

    attention = torch.zeros_like(input_ids)

    lengths = []

    for i, task in enumerate(batch):

        n = len(task["ids"])

        input_ids[i, :n] = torch.tensor(
            task["ids"]
        )

        attention[i, :n] = 1

        lengths.append(n - 2)

    hidden = model(
        input_ids=input_ids.to(device),
        attention_mask=attention.to(device),
        return_dict=True
    ).last_hidden_state

    assert hidden.dtype == torch.float32

    # Exclude the BOS, EOS and padding positions.
    content = hidden[:, 1:width-1, :]

    length = torch.tensor(
        lengths, device=device
    )

    mask = (
        torch.arange(
            width - 2, device=device
        )[None, :] < length[:, None]
    )

    content = content * mask.unsqueeze(-1)

    padded = num_blocks(width - 2) * BLOCK

    content = F.pad(
        content, (0, 0, 0, padded - (width - 2))
    )

    mask = F.pad(
        mask, (0, padded - (width - 2))
    )

    values = content.reshape(
        len(batch), -1, BLOCK, DIM
    ).sum(dim=2)

    counts = mask.reshape(
        len(batch), -1, BLOCK
    ).sum(dim=2)

    values = values / counts.clamp_min(
        1
    ).unsqueeze(-1)

    values = values.cpu().numpy()
    counts = counts.cpu().numpy()

    assert np.isfinite(values).all()

    return [
        (
            values[i, :num_blocks(n)],
            counts[i, :num_blocks(n)]
        )
        for i, n in enumerate(lengths)
    ]


def worker(output, shard):

    started = time.perf_counter()

    summary = cache.load(
        ORIGINAL / "summary.json"
    )

    plan = cache.load(
        ORIGINAL / "plan.json"
    )

    assert cache.file_hash(
        ORIGINAL / "plan.json"
    ) == summary["plan_sha256"]

    assert summary["test_encoded"] is False

    cache.verify_files(
        ORIGINAL, plan["manifest_hashes"]
    )

    old = ORIGINAL / f"shard_{shard}"

    old_summary = cache.load(old / "summary.json")

    cache.verify_files(
        old, old_summary["file_hashes"]
    )

    original_docs = {
        r["document_id"]: r
        for r in cache.rows(
            old / "documents.jsonl"
        )
    }

    previous_windows = np.load(
        old / "windows.npy",
        mmap_mode="r",
        allow_pickle=False
    )

    manifest = [
        r for r in cache.load(
            ORIGINAL / f"manifest_{shard}.json"
        )
        if r["kind"] == "code"
    ]

    parser_records = load_parser_inventory()

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = False

    tokenizer = AutoTokenizer.from_pretrained(
        bench.MODEL,
        local_files_only=True,
        use_fast=True
    )

    assert digest(
        tokenizer.backend_tokenizer.to_str().encode()
    ) == summary["tokenizer_backend_sha256"]

    model, info = AutoModel.from_pretrained(
        bench.MODEL,
        local_files_only=True,
        add_pooling_layer=False,
        torch_dtype=torch.float32,
        output_loading_info=True
    )

    assert not info["missing_keys"]
    assert not info["mismatched_keys"]
    assert not info["error_msgs"]

    assert bench.model_fingerprint(model) == (
        summary["model_state_sha256"]
    )

    model.requires_grad_(False)
    model.eval()
    model.to(device)

    assert WINDOW % BLOCK == 0

    print(
        f"[PASS] Shard {shard}: frozen encoder verified",
        flush=True
    )

    offsets = np.asarray(
        [0] + list(np.cumsum([
            num_blocks(r["tokens"] - 2)
            for r in manifest
        ])),
        dtype=np.int64
    )

    total_nodes = int(offsets[-1])

    root = output / f"shard_{shard}"

    root.mkdir(exist_ok=False)

    features = np.lib.format.open_memmap(
        root / "node_features.npy",
        mode="w+",
        dtype=np.float32,
        shape=(total_nodes, DIM)
    )

    counts = np.lib.format.open_memmap(
        root / "node_token_counts.npy",
        mode="w+",
        dtype=np.int32,
        shape=(total_nodes,)
    )

    np.save(
        root / "document_offsets.npy",
        offsets
    )

    totals = Counter()
    per_language = {}
    max_error = 0.0

    with (root / "graphs.jsonl").open(
        "w", encoding="utf-8"
    ) as f:

        for start in range(
            0, len(manifest), 128
        ):

            tasks = []
            records = []

            for j, item in enumerate(
                manifest[start:start+128],
                start=start
            ):

                key = item["document_id"]

                assert item["role"] in (
                    "train", "validation"
                )

                text, language, parse_error = read_source(
                    item, parser_records
                )

                encoded = tokenizer(
                    text,
                    add_special_tokens=False,
                    truncation=False,
                    return_attention_mask=False,
                    return_offsets_mapping=True,
                    verbose=False
                )

                ids = encoded["input_ids"]

                assert len(ids) == (
                    item["tokens"] - 2
                )

                token_hash = digest(
                    np.asarray(
                        ids, dtype="<i4"
                    ).tobytes()
                )

                reference = original_docs[key]

                assert token_hash == (
                    reference["token_ids_sha256"]
                )

                spans = byte_offsets(
                    text,
                    encoded["offset_mapping"]
                )

                assert len(spans) == len(ids)

                tree = get_parser(language).parse(
                    text.encode("utf-8")
                )

                assert bool(
                    tree.root_node.has_error
                ) == parse_error

                real, alignment = ast_edges(
                    tree, spans
                )

                shuffled, rewiring = rewire(
                    real, key
                )

                n_nodes = num_blocks(len(ids))

                assert n_nodes == (
                    offsets[j+1] - offsets[j]
                )

                for a, b in real + shuffled:

                    assert 0 <= a < b < n_nodes
                    assert b - a > 1

                assert len(real) == len(shuffled)

                chunks = bench.split_tokens(
                    ids, WINDOW
                )

                assert len(chunks) == (
                    item["window_count"]
                )

                node_start = int(offsets[j])

                for w, chunk in enumerate(chunks):

                    wrapped = (
                        tokenizer
                        .build_inputs_with_special_tokens(
                            chunk
                        )
                    )

                    assert wrapped[1:-1] == chunk

                    tasks.append({
                        "ids": wrapped,
                        "node_start": node_start,
                        "reference_window":
                            reference["window_start"] + w,
                        "document_id": key
                    })

                    node_start += num_blocks(
                        len(chunk)
                    )

                assert node_start == offsets[j+1]

                record = {
                    "document_id": key,
                    "language": language,
                    "role": item["role"],
                    "source_sha256":
                        item["source_sha256"],
                    "token_ids_sha256": token_hash,
                    "content_tokens": len(ids),
                    "node_start": int(offsets[j]),
                    "node_end": int(offsets[j+1]),
                    "parser_has_error": parse_error,
                    "sequential_edges_implicit": True,
                    "ast_edges": real,
                    "rewired_ast_edges": shuffled,
                    "alignment": alignment,
                    "rewiring": rewiring
                }

                records.append(record)

                c = per_language.setdefault(
                    language, Counter()
                )

                for target in (totals, c):

                    target["documents"] += 1
                    target["source_records"] += len(
                        item["aliases"]
                    )
                    target["nodes"] += n_nodes
                    target["content_tokens"] += len(ids)
                    target["parser_anomalies"] += int(
                        parse_error
                    )
                    target["ast_edges"] += len(real)
                    target["graphs_with_ast_edges"] += int(
                        bool(real)
                    )
                    target["rewired_edges"] += (
                        rewiring["changed_edges"]
                    )
                    target["graphs_changed_by_rewiring"] += int(
                        rewiring["changed_edges"] > 0
                    )

            tasks.sort(
                key=lambda r: (
                    -len(r["ids"]),
                    r["node_start"]
                )
            )

            for a in range(0, len(tasks), BATCH):

                batch = tasks[a:a+BATCH]

                result = encode_blocks(
                    model, batch,
                    tokenizer.pad_token_id,
                    device
                )

                for task, (x, c) in zip(
                    batch, result
                ):

                    n = len(task["ids"]) - 2

                    assert int(c.sum()) == n

                    assert np.all(c > 0)
                    assert np.all(c <= BLOCK)

                    pos = task["node_start"]

                    features[pos:pos+len(x)] = x
                    counts[pos:pos+len(c)] = c

                    reconstructed = np.average(
                        x, axis=0, weights=c
                    )

                    reference = previous_windows[
                        task["reference_window"]
                    ]

                    difference = float(
                        np.abs(
                            reconstructed - reference
                        ).max()
                    )

                    assert difference <= 1e-3, (
                        task["document_id"],
                        difference
                    )

                    max_error = max(
                        max_error, difference
                    )

            for record in records:

                a = record["node_start"]
                b = record["node_end"]

                assert int(counts[a:b].sum()) == (
                    record["content_tokens"]
                )

                f.write(json.dumps(
                    record, sort_keys=True
                ) + "\n")

            features.flush()
            counts.flush()
            f.flush()

            if (
                start % 1024 == 0
                or start + 128 >= len(manifest)
            ):

                print(
                    f"Shard {shard}: "
                    f"{totals['documents']}/{len(manifest)} "
                    f"graphs; {totals['nodes']:,} nodes; "
                    f"{totals['ast_edges']:,} AST edges; "
                    f"elapsed={time.perf_counter()-started:.1f}s",
                    flush=True
                )

    assert totals["documents"] == len(manifest)
    assert totals["nodes"] == total_nodes

    report = {
        "shard": shard,
        "representation": "ast_projected_token_blocks",
        "block_content_tokens": BLOCK,
        "embedding_dimension": DIM,
        "totals": dict(totals),
        "per_language": {
            k: dict(v)
            for k, v in per_language.items()
        },
        "model_state_sha256":
            summary["model_state_sha256"],
        "tokenizer_backend_sha256":
            summary["tokenizer_backend_sha256"],
        "maximum_window_reconstruction_error":
            max_error,
        "elapsed_seconds":
            time.perf_counter() - started,
        "test_encoded": False,
        "test_parsed": False,
        "file_hashes": {
            p.name: cache.file_hash(p)
            for p in sorted(root.iterdir())
            if p.is_file()
        }
    }

    cache.save(root / "summary.json", report)

    print("[PASS] Structural shard completed", shard)


def validate(output):

    original = cache.load(
        ORIGINAL / "summary.json"
    )

    plan = cache.load(
        ORIGINAL / "plan.json"
    )

    cache.verify_files(
        ORIGINAL, plan["manifest_hashes"]
    )

    seen = set()
    totals = Counter()
    by_language = {}
    reports = []
    max_error = 0.0

    for shard in (0, 1):

        root = output / f"shard_{shard}"

        report = cache.load(root / "summary.json")

        cache.verify_files(
            root, report["file_hashes"]
        )

        assert report["model_state_sha256"] == (
            original["model_state_sha256"]
        )

        assert report["tokenizer_backend_sha256"] == (
            original["tokenizer_backend_sha256"]
        )

        assert report["test_encoded"] is False
        assert report["test_parsed"] is False

        expected = {
            r["document_id"]: r
            for r in cache.load(
                ORIGINAL / f"manifest_{shard}.json"
            )
            if r["kind"] == "code"
        }

        docs = list(cache.rows(
            root / "graphs.jsonl"
        ))

        x = np.load(
            root / "node_features.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        c = np.load(
            root / "node_token_counts.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        offsets = np.load(
            root / "document_offsets.npy",
            allow_pickle=False
        )

        assert x.dtype == np.float32
        assert x.shape == (len(c), DIM)
        assert len(docs) == len(expected)

        assert len(offsets) == len(docs) + 1
        assert offsets[0] == 0
        assert offsets[-1] == len(c)
        assert np.all(np.diff(offsets) > 0)

        for a in range(0, len(x), 8192):

            assert np.isfinite(
                x[a:a+8192]
            ).all()

        local = set()
        calculated = Counter()

        for i, d in enumerate(docs):

            key = d["document_id"]

            assert key not in seen
            seen.add(key)
            local.add(key)

            ref = expected[key]

            assert d["role"] == ref["role"]
            assert d["role"] != "test"

            assert d["source_sha256"] == (
                ref["source_sha256"]
            )

            a, b = map(
                int, offsets[i:i+2]
            )

            assert d["node_start"] == a
            assert d["node_end"] == b

            assert b - a == num_blocks(
                ref["tokens"] - 2
            )

            assert np.all(c[a:b] > 0)
            assert np.all(c[a:b] <= BLOCK)

            assert int(c[a:b].sum()) == (
                ref["tokens"] - 2
            )

            real = [
                tuple(e) for e in d["ast_edges"]
            ]

            shuffled = [
                tuple(e)
                for e in d["rewired_ast_edges"]
            ]

            assert len(real) == len(set(real))

            assert len(shuffled) == len(set(shuffled))

            assert len(real) == len(shuffled)

            assert degrees(real) == degrees(shuffled)

            for u, v in real + shuffled:

                assert 0 <= u < v < b - a
                assert v - u > 1

            changed = len(
                set(real) - set(shuffled)
            )

            assert changed == (
                d["rewiring"]["changed_edges"]
            )

            calculated["documents"] += 1
            calculated["source_records"] += len(
                ref["aliases"]
            )
            calculated["nodes"] += b - a
            calculated["content_tokens"] += int(
                c[a:b].sum()
            )
            calculated["parser_anomalies"] += int(
                d["parser_has_error"]
            )
            calculated["ast_edges"] += len(real)
            calculated["graphs_with_ast_edges"] += int(
                bool(real)
            )
            calculated["rewired_edges"] += changed
            calculated["graphs_changed_by_rewiring"] += int(
                changed > 0
            )

        assert local == set(expected)

        for key, value in calculated.items():

            assert value == report["totals"].get(
                key, 0
            )

        totals.update(calculated)

        for language, values in report[
            "per_language"
        ].items():

            by_language.setdefault(
                language, Counter()
            ).update(values)

        max_error = max(
            max_error,
            report[
                "maximum_window_reconstruction_error"
            ]
        )

        reports.append(report)

        print("[PASS] Independently verified shard", shard)

    assert len(seen) == 62263

    assert totals["documents"] == 62263
    assert totals["source_records"] == 62290
    assert max_error <= 1e-3

    report = {
        "status": "verified_structural_development_cache",
        "representation": "ast_projected_token_blocks",
        "block_content_tokens": BLOCK,
        "totals": dict(totals),
        "per_language": {
            k: dict(v)
            for k, v in by_language.items()
        },
        "rewired_edge_fraction": (
            totals["rewired_edges"]
            / max(totals["ast_edges"], 1)
        ),
        "graphs_with_ast_edges_fraction": (
            totals["graphs_with_ast_edges"]
            / totals["documents"]
        ),
        "maximum_window_reconstruction_error":
            max_error,
        "original_cache_summary_sha256":
            cache.file_hash(
                ORIGINAL / "summary.json"
            ),
        "complete_token_coverage": True,
        "degree_preservation_verified": True,
        "population_changed": False,
        "test_encoded": False,
        "test_parsed": False,
        "test_evaluated": False,
        "shards": reports
    }

    cache.save(output / "summary.json", report)

    print(json.dumps(report, indent=2))

    print("[PASS] All development graphs represented")
    print("[PASS] Original window features reconstructed")
    print("[PASS] Edge counts and degrees preserved")
    print("[PASS] Complete content-token coverage")
    print("[PASS] No held-out test processing")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--stage",
        choices=("self-test", "worker", "validate"),
        required=True
    )

    p.add_argument("--output", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1))

    a = p.parse_args()

    if a.stage == "self-test":
        self_test()

    elif a.stage == "worker":
        worker(a.output, a.shard)

    elif a.stage == "validate":
        validate(a.output)
