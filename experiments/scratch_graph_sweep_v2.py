"""Reviewer-requested scratch graph optimization study."""
import os as _pairwise_os

import ast
import hashlib
import inspect
import json
import math
import random
import sys
import time

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch_geometric.nn import GATConv
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

GRAPH = AUDIT / "structural_cache_fold0_20261205_191304"

SCRATCH = (
    AUDIT /
    "scratch_embedding_pilot_20261206_172603/cache"
)

ROOT = AUDIT / "scratch_graph_sweep_v2"

LANGUAGES = ("python", "java")
DIMS = (64, 128)
LRS = (0.0003, 0.001)
SEEDS = (42, 123, 456)

BATCH = 64
EPOCHS = 30
PATIENCE = 7
WEIGHT_DECAY = 1e-4

BLOCK = 15
WINDOW = 510

torch.set_num_threads(4)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)

    return h.hexdigest()


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")

    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            sort_keys=True,
            allow_nan=False
        )+"\n"
    )

    tmp.replace(path)


def write_jsonl(path, records):
    tmp = path.with_suffix(path.suffix+".tmp")

    with tmp.open("w") as f:
        for r in records:
            f.write(
                json.dumps(r, sort_keys=True)+"\n"
            )

    tmp.replace(path)


def verify_cache(directory):
    manifest = json.loads(
        (directory/"manifest.json").read_text()
    )

    for name, expected in manifest["files"].items():
        assert file_sha(directory/name) == expected, name

    return manifest


def prepare():

    from transformers import AutoTokenizer
    import train_scratch_embeddings as previous

    pairs = [
        p for p in read_jsonl(SCRATCH/"pairs.jsonl")
        if p["language"] in LANGUAGES
    ]

    assert all(
        p["role"] in ("train", "validation")
        for p in pairs
    )

    print("===== LOAD EXISTING DEVELOPMENT SOURCES =====")

    sources, roles = previous.base.load_source_inventory()

    original_pairs = previous.natural.load_all()[1]

    original = {
        p["pair_id"]: p
        for p in original_pairs
    }

    assert all(
        p["pair_id"] in original
        for p in pairs
    )

    tokenizer = AutoTokenizer.from_pretrained(
        "microsoft/graphcodebert-base",
        local_files_only=True,
        use_fast=True
    )

    vocab_size = len(tokenizer)

    print("Tokenizer vocabulary:", vocab_size)
    print("Pretrained model weights loaded: False")

    for language in LANGUAGES:

        directory = ROOT/"cache"/language
        directory.mkdir(parents=True, exist_ok=True)

        if (directory/"manifest.json").exists():
            manifest = verify_cache(directory)
            print("[REUSE]", language, manifest["pairs"])
            continue

        selected = [
            p for p in pairs
            if p["language"] == language
        ]

        train = [
            p for p in selected
            if p["role"] == "train"
        ]

        validation = [
            p for p in selected
            if p["role"] == "validation"
        ]

        assert train and validation

        assert not (
            {p["component_id"] for p in train}
            &
            {p["component_id"] for p in validation}
        )

        source_map = {}
        source_roles = {}

        for p in selected:

            for side in ("left", "right"):

                digest = p[side+"_sha256"]

                if digest in source_roles:
                    assert source_roles[digest] == p["role"]

                source_roles[digest] = p["role"]

                source_map[digest] = (
                    original[p["pair_id"]],
                    side
                )

        graph_records = {}

        for shard in sorted(GRAPH.glob("shard_*")):

            counts = np.load(
                shard/"node_token_counts.npy",
                mmap_mode="r"
            )

            for record in read_jsonl(
                shard/"graphs.jsonl"
            ):

                digest = record["source_sha256"]

                if digest not in source_map:
                    continue

                assert record["language"] == language

                assert record["role"] == (
                    source_roles[digest]
                )

                assert digest not in graph_records

                begin = record["node_start"]
                end = record["node_end"]

                record["_counts"] = (
                    np.asarray(counts[begin:end])
                    .reshape(-1)
                    .astype(np.int64)
                    .tolist()
                )

                graph_records[digest] = record

        assert set(graph_records) == set(source_map)

        documents = sorted(source_map)

        offsets = [0]
        block_arrays = []
        count_arrays = []
        output_graphs = []

        print(
            f"Preparing {language}: "
            f"{len(train)} train, "
            f"{len(validation)} validation, "
            f"{len(documents)} programs",
            flush=True
        )

        for j in range(0, len(documents), 128):

            group = documents[j:j+128]
            texts = []

            for digest in group:

                pair, side = source_map[digest]

                raw, _ = previous.prep.source_bytes(
                    pair, side, sources
                )

                if isinstance(raw, str):
                    raw = raw.encode("utf-8")

                text = raw.decode("utf-8").strip()

                assert sha(text.encode("utf-8")) == digest

                texts.append(text)

            encoded = tokenizer(
                texts,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
                verbose=False
            )["input_ids"]

            for digest, ids in zip(group, encoded):

                record = graph_records[digest]

                assert len(ids) == record["content_tokens"]

                assert sha(
                    np.asarray(ids, dtype="<i4").tobytes()
                ) == record["token_ids_sha256"]

                assert ids
                assert min(ids) >= 0
                assert max(ids) < vocab_size

                chunks = []

                for w in range(0, len(ids), WINDOW):

                    window = ids[w:w+WINDOW]

                    chunks.extend(
                        window[b:b+BLOCK]
                        for b in range(0, len(window), BLOCK)
                    )

                node_counts = np.asarray(
                    [len(x) for x in chunks],
                    dtype=np.int64
                )

                assert node_counts.tolist() == record["_counts"]

                assert len(chunks) == (
                    record["node_end"]-record["node_start"]
                )

                block_ids = np.full(
                    (len(chunks), BLOCK),
                    vocab_size,
                    dtype=np.int32
                )

                for k, chunk in enumerate(chunks):
                    block_ids[k, :len(chunk)] = chunk

                edges = set()

                for a in range(len(chunks)-1):
                    edges.add((a, a+1))
                    edges.add((a+1, a))

                for a, b in record["ast_edges"]:

                    assert 0 <= a < len(chunks)
                    assert 0 <= b < len(chunks)

                    edges.add((a, b))
                    edges.add((b, a))

                block_arrays.append(block_ids)
                count_arrays.append(node_counts)

                output_graphs.append({
                    "source_sha256": digest,
                    "role": record["role"],
                    "node_count": len(chunks),
                    "edges": sorted(edges),
                    "token_ids_sha256":
                        record["token_ids_sha256"]
                })

                offsets.append(
                    offsets[-1]+len(chunks)
                )

            if j % 2048 == 0:
                print(
                    language,
                    min(j+128, len(documents)),
                    "/", len(documents),
                    flush=True
                )

        lookup = {
            digest: i
            for i, digest in enumerate(documents)
        }

        indices = np.asarray([
            [
                lookup[p["left_sha256"]],
                lookup[p["right_sha256"]]
            ]
            for p in selected
        ], dtype=np.int64)

        np.save(
            directory/"block_tokens.npy",
            np.concatenate(block_arrays)
        )

        np.save(
            directory/"counts.npy",
            np.concatenate(count_arrays)
        )

        np.save(
            directory/"offsets.npy",
            np.asarray(offsets, dtype=np.int64)
        )

        np.save(
            directory/"pair_indices.npy",
            indices
        )

        write_jsonl(
            directory/"graphs.jsonl",
            output_graphs
        )

        write_jsonl(
            directory/"pairs.jsonl",
            selected
        )

        files = [
            "block_tokens.npy",
            "counts.npy",
            "offsets.npy",
            "pair_indices.npy",
            "graphs.jsonl",
            "pairs.jsonl"
        ]

        manifest = {
            "language": language,
            "pairs": len(selected),
            "training_pairs": len(train),
            "validation_pairs": len(validation),
            "documents": len(documents),
            "graph_nodes": offsets[-1],
            "vocabulary_size": vocab_size,
            "all_token_hashes_verified": True,
            "all_node_counts_verified": True,
            "pretrained_node_features_used": False,
            "graph_representation":
                "cached projected AST with bidirectional sequential edges",
            "held_out_test_evaluated": False,
            "files": {
                name: file_sha(directory/name)
                for name in files
            }
        }

        save_json(
            directory/"manifest.json",
            manifest
        )

        print(json.dumps(manifest, indent=2))
        print("[PASS]", language, "scratch graph cache")


class ScratchStore:

    def __init__(self, language, device):

        directory = ROOT/"cache"/language

        self.manifest = verify_cache(directory)

        self.device = device

        self.tokens = torch.from_numpy(
            np.load(directory/"block_tokens.npy")
        ).long().to(device)

        self.counts = torch.from_numpy(
            np.load(directory/"counts.npy")
        ).float().to(device)

        self.offsets = np.load(
            directory/"offsets.npy"
        )

        self.indices = np.load(
            directory/"pair_indices.npy"
        )

        self.graphs = read_jsonl(
            directory/"graphs.jsonl"
        )

        self.pairs = read_jsonl(
            directory/"pairs.jsonl"
        )

        self.labels = np.asarray(
            [p["label"] for p in self.pairs],
            dtype=np.int64
        )

        self.train_ids = np.asarray([
            i for i,p in enumerate(self.pairs)
            if p["role"] == "train"
        ])

        self.val_ids = np.asarray([
            i for i,p in enumerate(self.pairs)
            if p["role"] == "validation"
        ])

        self.positions = []
        self.edges = []

        for i, graph in enumerate(self.graphs):

            self.positions.append(
                np.arange(
                    self.offsets[i],
                    self.offsets[i+1],
                    dtype=np.int64
                )
            )

            edges = np.asarray(
                graph["edges"],
                dtype=np.int64
            ).reshape(-1, 2).T

            self.edges.append(edges)

    def batch(self, pair_ids):

        paired = self.indices[pair_ids]

        assert paired.ndim == 2
        assert paired.shape[1] == 2

        # StructuralModel scores the second half
        # against the first half.
        graph_ids = np.concatenate([
            paired[:, 0],
            paired[:, 1]
        ])

        positions = []
        assignments = []
        edge_lists = []

        offset = 0

        for j, graph_id in enumerate(graph_ids):

            pos = self.positions[graph_id]

            positions.append(pos)

            assignments.append(
                np.full(len(pos), j, dtype=np.int64)
            )

            edge_lists.append(
                self.edges[graph_id]+offset
            )

            offset += len(pos)

        pos = torch.from_numpy(
            np.concatenate(positions)
        ).to(self.device)

        assignment = torch.from_numpy(
            np.concatenate(assignments)
        ).to(self.device)

        edges = torch.from_numpy(
            np.concatenate(edge_lists, axis=1)
        ).to(self.device)

        y = torch.from_numpy(
            self.labels[pair_ids]
        ).float().to(self.device)

        return (
            self.tokens[pos],
            self.counts[pos],
            edges,
            assignment,
            len(graph_ids),
            y
        )


def identify_graph_mode():

    from train_structural_pilot import StructuralModel

    source = inspect.getsource(StructuralModel)

    constants = [
        n.value
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and n.value
        and len(n.value) < 40
    ]

    candidates = list(dict.fromkeys(
        ["gat", "graph", "attention"]+constants
    ))

    for mode in candidates:

        try:

            model = StructuralModel(mode, False)

            gates = [
                m for m in model.modules()
                if isinstance(m, GATConv)
            ]

            if len(gates) != 2:
                continue

            x = torch.randn(4, 768)

            counts = torch.ones(4)

            edges = torch.tensor([
                [0,1,2,3],
                [1,0,3,2]
            ], dtype=torch.long)

            assignments = torch.tensor(
                [0,0,1,1],
                dtype=torch.long
            )

            output = model(
                x, counts, edges, assignments, 2
            ).reshape(-1)

            if output.numel() != 1:
                continue

            output.sum().backward()

            if not all(
                any(
                    p.grad is not None
                    for p in gate.parameters()
                )
                for gate in gates
            ):
                continue

            return mode, sha(source.encode())

        except Exception:
            continue

    raise RuntimeError(
        "Unable to establish the existing GAT mode. "
        "Inspect StructuralModel before training."
    )


class ScratchGraph(nn.Module):

    def __init__(self, vocab_size, dim, graph_mode):

        super().__init__()

        from train_structural_pilot import StructuralModel

        self.embedding = nn.Embedding(
            vocab_size+1,
            dim,
            padding_idx=vocab_size
        )

        nn.init.normal_(
            self.embedding.weight,
            mean=0.0,
            std=0.02
        )

        with torch.no_grad():
            self.embedding.weight[vocab_size].zero_()

        self.head = StructuralModel(
            graph_mode, False
        )

        projections = [
            (name, module)
            for name, module in self.head.named_modules()
            if isinstance(module, nn.Linear)
            and module.in_features == 768
        ]

        assert len(projections) == 1, (
            "Expected exactly one contextual input projection",
            [n for n,_ in projections]
        )

        name, old = projections[0]

        replacement = nn.Linear(
            dim,
            old.out_features,
            bias=old.bias is not None
        )

        parent, _, child = name.rpartition(".")

        owner = (
            self.head.get_submodule(parent)
            if parent else self.head
        )

        setattr(owner, child, replacement)

        assert sum(
            isinstance(m, GATConv)
            for m in self.head.modules()
        ) == 2

    def forward(
        self, tokens, counts,
        edges, assignment, size
    ):

        embedded = self.embedding(tokens)

        x = embedded.sum(dim=1)/counts.clamp_min(
            1
        ).unsqueeze(1)

        return self.head(
            x, counts, edges, assignment, size
        ).reshape(-1)



@torch.inference_mode()
def check_pair_alignment(model, store):

    was_training = model.training
    model.eval()

    ids = store.val_ids[:8].copy()

    assert len(ids) == 8

    original = store.indices[ids].copy()

    expected = np.concatenate([
        original[:, 0],
        original[:, 1]
    ])

    batch = store.batch(ids)

    tokens, counts, edges, assignment, size, y = batch

    assert size == 2 * len(ids)

    for j, graph_id in enumerate(expected):

        positions = torch.as_tensor(
            store.positions[graph_id],
            device=store.device
        )

        assert torch.equal(
            tokens[assignment == j],
            store.tokens[positions]
        )

        assert torch.equal(
            counts[assignment == j],
            store.counts[positions]
        )

    scores = model(*batch[:-1])

    independent = torch.cat([
        model(*store.batch(
            np.asarray([i], dtype=np.int64)
        )[:-1])
        for i in ids
    ])

    reordered = model(
        *store.batch(ids[::-1].copy())[:-1]
    ).flip(0)

    try:

        store.indices[ids] = original[:, ::-1].copy()

        swapped = model(
            *store.batch(ids)[:-1]
        )

    finally:

        store.indices[ids] = original

    errors = {
        "batch_independence_error": float(
            (scores - independent).abs().max().item()
        ),
        "batch_reordering_error": float(
            (scores - reordered).abs().max().item()
        ),
        "pair_swap_error": float(
            (scores + swapped).abs().max().item()
        )
    }

    assert all(
        np.isfinite(v) and v <= 1e-4
        for v in errors.values()
    ), errors

    model.train(was_training)

    print(
        "[PASS] Pair alignment and antisymmetry",
        json.dumps(errors),
        flush=True
    )

    return {
        "graph_order_verified": True,
        "pairs_checked": len(ids),
        **errors
    }


def metric(y, score):

    y = np.asarray(y)
    score = np.asarray(score)

    pred = (score > 0).astype(np.int64)

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(
            y, pred,
            labels=[0,1],
            average="macro",
            zero_division=0
        )),
        "auc": float(roc_auc_score(y, score)),
        "predicted_right_fraction":
            float(pred.mean()),
        "ties": int((score == 0).sum())
    }


@torch.no_grad()
def evaluate(model, store):

    model.eval()

    predictions = []
    targets = []
    loss_sum = 0.0

    for begin in range(0, len(store.val_ids), BATCH):

        ids = store.val_ids[begin:begin+BATCH]

        tokens, counts, edges, assignment, size, y = (
            store.batch(ids)
        )

        logits = model(
            tokens, counts, edges, assignment, size
        )

        assert logits.shape == y.shape
        assert torch.isfinite(logits).all().item()

        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, y, reduction="sum"
        )

        loss_sum += loss.item()

        predictions.extend(
            logits.cpu().numpy().tolist()
        )

        targets.extend(
            y.cpu().numpy().tolist()
        )

    result = metric(targets, predictions)

    result["loss"] = (
        loss_sum/len(targets)
    )

    return result, predictions


def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run(language, store, dim, lr, seed,
        graph_mode, model_sha):

    directory = (
        ROOT/"models"/language/
        f"dim_{dim}_lr_{lr:g}_seed_{seed}"
    )

    directory.mkdir(parents=True, exist_ok=True)

    config = {
        "language": language,
        "embedding_dim": dim,
        "learning_rate": lr,
        "seed": seed,
        "batch_size": BATCH,
        "maximum_epochs": EPOCHS,
        "early_stopping_patience": PATIENCE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip": 1.0,
        "precision": "float32",
        "graph_mode": graph_mode,
        "structural_model_sha256": model_sha,
        "runner_sha256": file_sha(Path(__file__)),
        "cache_manifest_sha256": file_sha(
            ROOT/"cache"/language/"manifest.json"
        ),
        "pretrained_weights_used": False,
        "held_out_test_evaluated": False
    }

    summary_path = directory/"summary.json"

    if summary_path.exists():

        summary = json.loads(
            summary_path.read_text()
        )

        assert summary["config"] == config

        for filename, digest in summary["files"].items():
            assert file_sha(directory/filename) == digest

        print("[REUSE]", directory.name, flush=True)
        return summary

    save_json(directory/"config.json", config)

    seed_all(seed)

    model = ScratchGraph(
        store.manifest["vocabulary_size"],
        dim,
        graph_mode
    ).to(store.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=WEIGHT_DECAY
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    rng = np.random.default_rng(seed)

    history = []
    best_f1 = -1.0
    best_epoch = 0
    stale = 0

    started = time.monotonic()

    print(
        f"\n===== {language} dim={dim} "
        f"lr={lr} seed={seed} =====",
        flush=True
    )

    print("Trainable parameters:", parameters)

    for epoch in range(1, EPOCHS+1):

        model.train()

        order = rng.permutation(
            store.train_ids
        )

        train_loss = 0.0
        train_correct = 0

        for begin in range(0, len(order), BATCH):

            ids = order[begin:begin+BATCH]

            tokens, counts, edges, assignment, size, y = (
                store.batch(ids)
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                tokens, counts, edges, assignment, size
            )

            assert logits.shape == y.shape

            loss = (
                nn.functional.binary_cross_entropy_with_logits(
                    logits, y
                )
            )

            assert torch.isfinite(loss).item()

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
                error_if_nonfinite=True
            )

            optimizer.step()

            train_loss += (
                loss.item()*len(ids)
            )

            train_correct += (
                ((logits.detach() > 0) == y.bool())
                .sum()
                .item()
            )

        validation, predictions = evaluate(
            model, store
        )

        row = {
            "epoch": epoch,
            "train_loss":
                train_loss/len(order),
            "train_accuracy":
                train_correct/len(order),
            "validation": validation
        }

        history.append(row)

        save_json(
            directory/"history.json",
            history
        )

        print(
            f"{language} dim={dim} lr={lr} "
            f"seed={seed} epoch={epoch:02d} "
            f"loss={row['train_loss']:.5f} "
            f"val_f1={validation['macro_f1']:.5f} "
            f"val_acc={validation['accuracy']:.5f}",
            flush=True
        )

        if validation["macro_f1"] > best_f1:

            best_f1 = validation["macro_f1"]
            best_epoch = epoch
            stale = 0

            tmp = directory/"best_model.pt.tmp"

            torch.save(
                {
                    "config": config,
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "validation": validation
                },
                tmp
            )

            tmp.replace(
                directory/"best_model.pt"
            )

        else:

            stale += 1

        if stale >= PATIENCE:
            break

    checkpoint = torch.load(
        directory/"best_model.pt",
        map_location=store.device
    )

    model.load_state_dict(checkpoint["model"])

    alignment_verification = check_pair_alignment(
        model, store
    )

    final, predictions = evaluate(model, store)

    assert abs(
        final["macro_f1"]-best_f1
    ) < 1e-8

    records = []

    for i, score in zip(
        store.val_ids, predictions
    ):

        record = dict(store.pairs[int(i)])

        record.update({
            "right_preference_logit": float(score),
            "prediction": int(score > 0)
        })

        records.append(record)

    write_jsonl(
        directory/"validation_predictions.jsonl",
        records
    )

    summary = {
        "status": "completed",
        "pair_alignment_verification":
            alignment_verification,
        "config": config,
        "trainable_parameters": parameters,
        "embedding_parameters":
            (store.manifest["vocabulary_size"]+1)*dim,
        "training_pairs": len(store.train_ids),
        "validation_pairs": len(store.val_ids),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "validation": final,
        "elapsed_seconds":
            time.monotonic()-started,
        "files": {
            name: file_sha(directory/name)
            for name in (
                "history.json",
                "best_model.pt",
                "validation_predictions.jsonl"
            )
        }
    }

    save_json(summary_path, summary)

    print(
        "[PASS] Completed",
        directory.name,
        json.dumps(final),
        flush=True
    )

    del model, optimizer, checkpoint

    torch.cuda.empty_cache()

    return summary


def train(language):

    assert language in LANGUAGES

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    device = torch.device("cuda:0")

    print(
        "GPU:",
        torch.cuda.get_device_name(device),
        flush=True
    )

    mode, model_sha = identify_graph_mode()

    print("Verified existing graph mode:", mode)

    store = ScratchStore(language, device)

    seed_all(42)

    fixture = ScratchGraph(
        store.manifest["vocabulary_size"],
        64,
        mode
    ).to(device)

    check_pair_alignment(fixture, store)

    del fixture
    torch.cuda.empty_cache()

    for dim in DIMS:
        for lr in LRS:
            for seed in SEEDS:
                run(
                    language, store,
                    dim, lr, seed,
                    mode, model_sha
                )

    print("[PASS]", language, "12 runs completed")


def summarize():

    groups = defaultdict(list)
    records = []

    for language in LANGUAGES:
        for dim in DIMS:
            for lr in LRS:
                for seed in SEEDS:

                    directory = (
                        ROOT/"models"/language/
                        f"dim_{dim}_lr_{lr:g}_seed_{seed}"
                    )

                    summary = json.loads(
                        (directory/"summary.json").read_text()
                    )

                    assert summary["status"] == "completed"

                    for name, digest in summary["files"].items():
                        assert file_sha(
                            directory/name
                        ) == digest

                    records.append(summary)

                    groups[
                        (language, dim, lr)
                    ].append(summary)

    assert len(records) == 24

    comparisons = []

    for (language, dim, lr), runs in sorted(
        groups.items()
    ):

        assert len(runs) == 3

        result = {
            "language": language,
            "embedding_dim": dim,
            "learning_rate": lr,
            "seeds": SEEDS,
            "runs": len(runs),
            "trainable_parameters":
                runs[0]["trainable_parameters"]
        }

        for name in (
            "macro_f1",
            "accuracy",
            "auc"
        ):

            values = [
                r["validation"][name]
                for r in runs
            ]

            result[name] = {
                "mean": float(np.mean(values)),
                "sd": float(np.std(values, ddof=1)),
                "individual": values
            }

        comparisons.append(result)

        print(
            language,
            "dim", dim,
            "lr", lr,
            "F1",
            f"{result['macro_f1']['mean']:.4f}",
            "+/-",
            f"{result['macro_f1']['sd']:.4f}"
        )

    best = {
        language: max(
            [
                r for r in comparisons
                if r["language"] == language
            ],
            key=lambda r: r["macro_f1"]["mean"]
        )
        for language in LANGUAGES
    }

    summary = {
        "completed_runs": 24,
        "languages": LANGUAGES,
        "comparisons": comparisons,
        "best_development_configurations": best,
        "all_training_histories_preserved": True,
        "all_prediction_checksums_verified": True,
        "pretrained_weights_used": False,
        "held_out_test_evaluated": False,
        "selection_basis":
            "mean validation macro-F1 across three seeds"
    }

    save_json(ROOT/"summary.json", summary)

    print(json.dumps(summary, indent=2))

    print(
        "[PASS] All 24 scratch graph runs verified"
    )


if __name__ == "__main__":

    command = sys.argv[1]

    if command == "prepare":
        prepare()

    elif command == "train":
        train(sys.argv[2])

    elif command == "summarize":
        summarize()

    else:
        raise ValueError(command)

