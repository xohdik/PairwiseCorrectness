"""Matched heuristic dependency connectivity experiment."""
import os as _pairwise_os

import argparse
import gzip
import hashlib
import json
import time

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch_geometric.nn import GATConv, global_add_pool
from torch_geometric.utils import softmax

import train_pairwise_pilot as pilot
import train_structural_pilot as graph
import controlled_leakage_pilot as base
import neural_leakage_pilot as neural
import natural_split_pilot as natural


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

HDF = AUDIT / "dependency_edge_cache_20261205_224556"

BIAS = AUDIT / "dependency_bias_audit_20261205_223943"

LANGUAGES = ("python", "java", "ruby")

MODES = (
    "G-Seq",
    "G-AST",
    "G-HDF",
    "G-HDF-Rewire",
    "G-AST-HDF"
)

ASSIGNMENTS = {
    0: ("G-Seq", "G-HDF", "G-AST-HDF"),
    1: ("G-AST", "G-HDF-Rewire")
}

SEED = 42
BATCH = 64
EPOCHS = 10
LR = 3e-4
WD = 1e-4

N_TRAIN = 12045
N_VALIDATION = 3020


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def load(path):

    return json.loads(path.read_text())


def save(path, obj):

    path.write_text(
        json.dumps(
            obj, indent=2, sort_keys=True
        ) + "\n"
    )


def rows(path):

    with path.open() as f:

        for line in f:

            yield json.loads(line)


def identity(r):

    return tuple(
        r[field]
        for field in (
            "pair_id",
            "problem_id",
            "component_id",
            "language",
            "slot",
            "label"
        )
    )


def population():

    records = natural.load_population(1)

    train = [
        r for r in records
        if r["language"] in LANGUAGES
        and r["fold_roles"][0] == "train"
    ]

    validation = [
        r for r in records
        if r["language"] in LANGUAGES
        and r["fold_roles"][0] == "validation"
    ]

    assert len(train) == N_TRAIN
    assert len(validation) == N_VALIDATION

    assert not {
        r["component_id"] for r in train
    }.intersection(
        r["component_id"] for r in validation
    )

    assert not {
        h for r in train
        for h in base.hashes(r)
    }.intersection(
        h for r in validation
        for h in base.hashes(r)
    )

    assert all(
        r["fold_roles"][0] != "test"
        for r in train + validation
    )

    return train, validation


def degrees(edges):

    result = Counter()

    for a, b in edges:

        result[a] += 1
        result[b] += 1

    return result


def checked_edges(values, nodes):

    result = [
        tuple(map(int, e))
        for e in values
    ]

    assert len(result) == len(set(result))

    assert all(
        0 <= a < b < nodes
        and b - a > 1
        for a, b in result
    )

    return sorted(result)


def dependency_records():

    summary = load(HDF / "summary.json")

    archive = HDF / "dependency_graphs.jsonl.gz"

    assert sha(archive) == (
        summary["dependency_graphs_sha256"]
    )

    assert sha(
        graph.GRAPH / "summary.json"
    ) == summary["graph_cache_summary_sha256"]

    assert summary["test_evaluated"] is False

    result = {}

    with gzip.open(
        archive, "rt", encoding="utf-8"
    ) as f:

        for line in f:

            r = json.loads(line)

            key = (
                r["language"],
                r["source_sha256"]
            )

            assert key not in result

            assert r["language"] in LANGUAGES

            assert r["role"] in (
                "train", "validation"
            )

            result[key] = r

    assert len(result) == 30114

    return result


def extract_digest(value):

    if isinstance(value, str):

        if (
            len(value) == 64
            and all(
                c in "0123456789abcdef"
                for c in value.lower()
            )
        ):

            return value.lower()

    if isinstance(value, dict):

        for key in ("sha256", "digest", "hash"):

            if key in value:

                result = extract_digest(value[key])

                if result:
                    return result

    return None


def find_file_digest(obj, filename):

    if isinstance(obj, dict):

        for key, value in obj.items():

            if Path(str(key)).name == filename:

                result = extract_digest(value)

                if result:
                    return result

        for key in ("filename", "file", "path", "name"):

            if (
                key in obj
                and isinstance(obj[key], str)
                and Path(obj[key]).name == filename
            ):

                result = extract_digest(obj)

                if result:
                    return result

        for value in obj.values():

            result = find_file_digest(
                value, filename
            )

            if result:
                return result

    elif isinstance(obj, list):

        for value in obj:

            result = find_file_digest(
                value, filename
            )

            if result:
                return result

    return None


class GraphStore:

    def __init__(self, device):

        dependencies = dependency_records()

        bias = load(BIAS / "summary.json")

        self.lookup = {}
        self.docs = []
        self.edges = {}

        feature_parts = []
        count_parts = []

        offset = 0

        for shard in sorted(
            graph.GRAPH.glob("shard_*")
        ):

            if not shard.is_dir():
                continue

            metadata = shard / "graphs.jsonl"

            relative = str(
                metadata.relative_to(graph.GRAPH)
            )

            assert sha(metadata) == (
                bias["graph_metadata_hashes"][relative]
            )

            shard_summary = load(
                shard / "summary.json"
            )

            for filename in (
                "node_features.npy",
                "node_token_counts.npy"
            ):

                expected = find_file_digest(
                    shard_summary, filename
                )

                assert expected is not None, (
                    "Cannot establish cached file checksum",
                    shard, filename,
                    list(shard_summary)
                )

                assert sha(
                    shard / filename
                ) == expected

            features = np.load(
                shard / "node_features.npy",
                mmap_mode="r",
                allow_pickle=False
            )

            counts = np.load(
                shard / "node_token_counts.npy",
                mmap_mode="r",
                allow_pickle=False
            )

            assert features.ndim == 2
            assert features.shape[1] == 768

            assert features.dtype == np.float32

            counts = counts.reshape(-1)

            assert len(features) == len(counts)

            for g in rows(metadata):

                if g["language"] not in LANGUAGES:
                    continue

                key = (
                    g["language"],
                    g["source_sha256"]
                )

                assert key not in self.lookup

                d = dependencies[key]

                for field in (
                    "document_id",
                    "role",
                    "source_sha256",
                    "token_ids_sha256",
                    "content_tokens",
                    "node_start",
                    "node_end"
                ):

                    assert d[field] == g[field]

                start = g["node_start"]
                end = g["node_end"]

                assert 0 <= start < end <= len(features)

                nodes = end - start

                assert nodes == d["node_count"]

                block_counts = np.asarray(
                    counts[start:end]
                )

                assert np.all(block_counts > 0)
                assert np.all(block_counts <= 15)

                assert int(block_counts.sum()) == (
                    g["content_tokens"]
                )

                ast = checked_edges(
                    g["ast_edges"], nodes
                )

                hdf = checked_edges(
                    d["hdf_edges"], nodes
                )

                rewired = checked_edges(
                    d["rewired_hdf_edges"], nodes
                )

                combined = checked_edges(
                    d["ast_hdf_edges"], nodes
                )

                assert degrees(hdf) == degrees(rewired)

                assert set(combined) == (
                    set(ast) | set(hdf)
                )

                doc_id = len(self.docs)

                self.lookup[key] = doc_id

                self.docs.append({
                    "key": key,
                    "role": g["role"],
                    "start": offset,
                    "end": offset + nodes,
                    "usable": bool(hdf),
                    "changed": hdf != rewired,
                    "adds_beyond_ast":
                        bool(set(hdf) - set(ast))
                })

                feature_parts.append(
                    np.array(
                        features[start:end],
                        dtype=np.float32,
                        copy=True
                    )
                )

                count_parts.append(
                    np.array(
                        block_counts,
                        dtype=np.float32,
                        copy=True
                    )
                )

                self.edges[doc_id] = {
                    "G-Seq": self.make_edges(
                        nodes, []
                    ),
                    "G-AST": self.make_edges(
                        nodes, ast
                    ),
                    "G-HDF": self.make_edges(
                        nodes, hdf
                    ),
                    "G-HDF-Rewire": self.make_edges(
                        nodes, rewired
                    ),
                    "G-AST-HDF": self.make_edges(
                        nodes, combined
                    )
                }

                offset += nodes

            print(
                "[PASS] Verified structural shard",
                shard.name,
                flush=True
            )

        assert set(self.lookup) == set(dependencies)

        assert len(self.docs) == 30114
        assert offset == 1099873

        features = np.concatenate(
            feature_parts, axis=0
        )

        counts = np.concatenate(
            count_parts, axis=0
        )

        assert features.shape == (
            1099873, 768
        )

        assert np.isfinite(features).all()

        self.features = torch.from_numpy(
            features
        ).to(device)

        self.counts = torch.from_numpy(
            counts
        ).to(device)

        self.device = device

        print(
            "[PASS] All supported-language features loaded"
        )

        print(
            "Node feature cache GiB:",
            self.features.numel()
            * self.features.element_size()
            / 1024**3
        )

    @staticmethod
    def make_edges(nodes, extra):

        undirected = [
            (i, i + 1)
            for i in range(nodes - 1)
        ] + list(extra)

        if not undirected:

            return np.empty(
                (2, 0), dtype=np.int64
            )

        pairs = np.asarray(
            undirected, dtype=np.int64
        )

        edges = np.concatenate(
            [pairs, pairs[:, ::-1]],
            axis=0
        )

        return edges.T.copy()

    def pair_indices(self, records):

        indices = []

        for r in records:

            pair = []

            for side in ("left", "right"):

                key = (
                    r["language"],
                    r[side + "_sha256"]
                )

                i = self.lookup[key]

                assert self.docs[i]["role"] == (
                    r["fold_roles"][0]
                )

                pair.append(i)

            indices.append(pair)

        return np.asarray(
            indices, dtype=np.int64
        )

    def batch(self, ids, mode):

        nodes = []
        edges = []
        assignments = []

        offset = 0

        for graph_id, document in enumerate(
            ids.reshape(-1)
        ):

            doc = self.docs[int(document)]

            start = doc["start"]
            end = doc["end"]

            n = end - start

            nodes.append(
                np.arange(
                    start, end, dtype=np.int64
                )
            )

            edges.append(
                self.edges[int(document)][mode]
                + offset
            )

            assignments.append(
                np.full(
                    n, graph_id, dtype=np.int64
                )
            )

            offset += n

        def tensor(array):

            return torch.from_numpy(
                array
            ).to(self.device)

        index = tensor(
            np.concatenate(nodes)
        )

        edge_index = tensor(
            np.concatenate(edges, axis=1)
        )

        batch = tensor(
            np.concatenate(assignments)
        )

        return (
            self.features.index_select(0, index),
            self.counts.index_select(0, index),
            edge_index,
            batch,
            ids.size
        )


class StructuralModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.project = nn.Sequential(
            nn.Linear(768, 128),
            nn.LayerNorm(128),
            nn.GELU()
        )

        self.layers = nn.ModuleList([
            GATConv(
                128, 32,
                heads=4,
                concat=True,
                dropout=0.1,
                add_self_loops=True
            )
            for _ in range(2)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(128)
            for _ in range(2)
        ])

        self.dropout = nn.Dropout(0.1)

        self.pool_gate = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.scorer = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )

    def forward(
        self, x, counts,
        edge_index, batch, graph_count
    ):

        h = self.project(x)

        for layer, norm in zip(
            self.layers, self.norms
        ):

            message = layer(h, edge_index)

            message = nn.functional.elu(message)

            h = h + self.dropout(
                norm(message)
            )

        gate = (
            self.pool_gate(h).squeeze(-1)
            + counts.log()
        )

        weights = softmax(
            gate, batch,
            num_nodes=graph_count
        )

        pooled = global_add_pool(
            h * weights.unsqueeze(-1),
            batch,
            size=graph_count
        )

        scores = self.scorer(
            pooled
        ).reshape(-1, 2)

        return scores[:, 1] - scores[:, 0]


def parameter_count(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def self_test():

    pilot.seed_everything(SEED)

    model = StructuralModel()

    assert parameter_count(model) == 157954

    model.eval()

    x = torch.randn(8, 768)

    counts = torch.tensor(
        [15., 15., 15., 8.] * 2
    )

    e = GraphStore.make_edges(
        4, [(0, 3)]
    )

    edge_index = torch.from_numpy(
        np.concatenate([e, e + 4], axis=1)
    )

    batch = torch.tensor(
        [0] * 4 + [1] * 4
    )

    z = model(
        x, counts, edge_index,
        batch, 2
    )

    swapped = model(
        torch.cat([x[4:], x[:4]]),
        counts,
        edge_index,
        batch, 2
    )

    identical = model(
        torch.cat([x[:4], x[:4]]),
        counts,
        edge_index,
        batch, 2
    )

    assert torch.allclose(
        z, -swapped,
        atol=1e-6, rtol=0
    )

    assert torch.allclose(
        identical,
        torch.zeros_like(identical),
        atol=1e-6, rtol=0
    )

    z.backward()

    assert all(
        torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.grad is not None
    )

    print("[PASS] Matched graph parameter count: 157954")
    print("[PASS] Swap and identical-input invariance")
    print("[PASS] Finite gradient self-test")


def manifest(root):

    train, validation = population()

    data = {
        "training_pair_ids": [
            r["pair_id"] for r in train
        ],
        "validation_pair_ids": [
            r["pair_id"] for r in validation
        ],
        "training_languages": dict(
            Counter(r["language"] for r in train)
        ),
        "validation_languages": dict(
            Counter(r["language"] for r in validation)
        ),
        "dataset_summary_sha256":
            sha(pilot.DATASET / "summary.json"),
        "graph_cache_summary_sha256":
            sha(graph.GRAPH / "summary.json"),
        "dependency_cache_summary_sha256":
            sha(HDF / "summary.json"),
        "script_sha256": sha(Path(__file__)),
        "test_evaluated": False
    }

    path = root / "manifest.json"

    if path.exists():

        assert load(path) == data

    else:

        save(path, data)

    print("[PASS] Exact matched population verified")

    return train, validation


def model_hash(model):

    h = hashlib.sha256()

    for name, value in sorted(
        model.state_dict().items()
    ):

        h.update(name.encode())

        h.update(
            value.detach().cpu().contiguous()
            .numpy().tobytes()
        )

    return h.hexdigest()


def train_model(
    root, mode, store,
    train, validation
):

    started = time.perf_counter()

    output = root / mode

    output.mkdir(
        parents=True, exist_ok=False
    )

    train_ids = store.pair_indices(train)

    val_ids = store.pair_indices(validation)

    train_y = np.asarray(
        [r["label"] for r in train],
        dtype=np.float32
    )

    pilot.seed_everything(SEED)

    model = StructuralModel().to(
        store.device
    )

    assert parameter_count(model) == 157954

    initial_hash = model_hash(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WD
    )

    generator = torch.Generator()

    generator.manual_seed(SEED)

    history = []

    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, EPOCHS + 1):

        model.train()

        order = torch.randperm(
            len(train),
            generator=generator
        ).numpy()

        total_loss = 0.0
        total_pairs = 0

        for start in range(
            0, len(train), BATCH
        ):

            idx = order[start:start+BATCH]

            ids = train_ids[idx]

            target = torch.from_numpy(
                train_y[idx]
            ).to(store.device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(
                *store.batch(ids, mode)
            )

            assert logits.shape == target.shape

            loss = (
                nn.functional
                .binary_cross_entropy_with_logits(
                    logits, target
                )
            )

            assert torch.isfinite(loss)

            loss.backward()

            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            assert torch.isfinite(norm)

            optimizer.step()

            total_loss += float(
                loss.detach().item()
            ) * len(idx)

            total_pairs += len(idx)

        assert total_pairs == N_TRAIN

        history.append({
            "epoch": epoch,
            "training_loss":
                total_loss / total_pairs
        })

        print(
            f"{mode:13s} "
            f"epoch={epoch:02d} "
            f"loss={total_loss/total_pairs:.5f}",
            flush=True
        )

    # No validation-based model selection.

    model.eval()

    probabilities = []

    maximum_swap_error = 0.0

    with torch.inference_mode():

        for start in range(
            0, len(validation), BATCH
        ):

            ids = val_ids[start:start+BATCH]

            z = model(
                *store.batch(ids, mode)
            )

            z_swap = model(
                *store.batch(
                    ids[:, ::-1], mode
                )
            )

            p = torch.sigmoid(z)

            p_swap = torch.sigmoid(z_swap)

            error = float(
                (p + p_swap - 1)
                .abs().max().item()
            )

            maximum_swap_error = max(
                maximum_swap_error, error
            )

            probabilities.extend(
                p.cpu().numpy().tolist()
            )

    assert maximum_swap_error <= 1e-5

    probabilities = np.asarray(
        probabilities, dtype=np.float64
    )

    assert probabilities.shape == (
        N_VALIDATION,
    )

    assert np.isfinite(probabilities).all()

    y = np.asarray([
        r["label"] for r in validation
    ])

    metrics = base.metrics(
        y, probabilities
    )

    pred_path = output / "predictions.jsonl"

    with pred_path.open("w") as f:

        for r, p in zip(
            validation, probabilities
        ):

            record = {
                field: r[field]
                for field in (
                    "pair_id",
                    "problem_id",
                    "component_id",
                    "language",
                    "slot",
                    "label"
                )
            }

            record.update({
                "role": "validation",
                "probability_right_accepted":
                    float(p)
            })

            f.write(
                json.dumps(record, sort_keys=True)
                + "\n"
            )

    save(
        output / "history.json",
        history
    )

    torch.save(
        {
            key: value.detach().cpu()
            for key, value
            in model.state_dict().items()
        },
        output / "final_model.pt"
    )

    summary = {
        "model": mode,
        "training_seed": SEED,
        "fixed_epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "weight_decay": WD,
        "trainable_parameters": 157954,
        "training_pairs": len(train),
        "validation_pairs": len(validation),
        "initial_model_sha256": initial_hash,
        "manifest_sha256":
            sha(root / "manifest.json"),
        "script_sha256": sha(Path(__file__)),
        "maximum_swap_probability_error":
            maximum_swap_error,
        "metrics": metrics,
        "evaluation_used_for_selection": False,
        "test_evaluated": False,
        "precision": "float32",
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "peak_reserved_mib":
            torch.cuda.max_memory_reserved()
            / 1024**2,
        "elapsed_seconds":
            time.perf_counter() - started,
        "file_hashes": {
            p.name: sha(p)
            for p in sorted(output.iterdir())
            if p.is_file()
        }
    }

    save(
        output / "summary.json",
        summary
    )

    print(
        f"[PASS] {mode} "
        f"accuracy={metrics['accuracy']:.4f} "
        f"F1={metrics['macro_f1']:.4f} "
        f"AUC={metrics['roc_auc']:.4f}",
        flush=True
    )

    del model, optimizer


def worker(root, worker_id):

    assert torch.cuda.is_available()

    torch.backends.cuda.matmul.allow_tf32 = False

    device = torch.device("cuda:0")

    train, validation = manifest(root)

    store = GraphStore(device)

    for mode in ASSIGNMENTS[worker_id]:

        train_model(
            root, mode, store,
            train, validation
        )

    print(
        f"[PASS] Worker {worker_id} completed",
        flush=True
    )


def compare(root):

    train, validation = manifest(root)

    y = np.asarray([
        r["label"] for r in validation
    ])

    components = [
        r["component_id"] for r in validation
    ]

    probabilities = {}
    summaries = {}

    for mode in MODES:

        path = root / mode

        s = load(path / "summary.json")

        assert s["model"] == mode

        assert s["training_seed"] == SEED

        assert s["fixed_epochs"] == EPOCHS

        assert s["batch_size"] == BATCH

        assert s["learning_rate"] == LR

        assert s["weight_decay"] == WD

        assert s["trainable_parameters"] == 157954

        assert s["training_pairs"] == N_TRAIN

        assert s["validation_pairs"] == N_VALIDATION

        assert s["manifest_sha256"] == (
            sha(root / "manifest.json")
        )

        assert s["script_sha256"] == sha(
            Path(__file__)
        )

        assert s["test_evaluated"] is False

        assert s[
            "evaluation_used_for_selection"
        ] is False

        for filename, expected in s[
            "file_hashes"
        ].items():

            assert sha(
                path / filename
            ) == expected

        history = load(path / "history.json")

        assert [
            r["epoch"] for r in history
        ] == list(range(1, EPOCHS + 1))

        assert all(
            np.isfinite(r["training_loss"])
            for r in history
        )

        predictions = list(
            rows(path / "predictions.jsonl")
        )

        assert [
            identity(r) for r in predictions
        ] == [
            identity(r) for r in validation
        ]

        p = np.asarray([
            r["probability_right_accepted"]
            for r in predictions
        ])

        assert np.isfinite(p).all()

        assert np.all(p >= 0)
        assert np.all(p <= 1)

        computed = base.metrics(y, p)

        for field, value in computed.items():

            assert abs(
                value - s["metrics"][field]
            ) <= 1e-10

        probabilities[mode] = p

        summaries[mode] = s

    assert len({
        s["initial_model_sha256"]
        for s in summaries.values()
    }) == 1

    bootstrap, n_components = (
        neural.component_bootstrap(
            y, probabilities, components
        )
    )

    metrics = {
        mode: base.metrics(y, p)
        for mode, p in probabilities.items()
    }

    print("\n===== MATCHED GRAPH PERFORMANCE =====")

    for mode in MODES:

        m = metrics[mode]

        print(
            f"{mode:13s} "
            f"accuracy={m['accuracy']:.4f} "
            f"F1={m['macro_f1']:.4f} "
            f"AUC={m['roc_auc']:.4f}"
        )

    contrasts = []

    print("\n===== PAIRED STRUCTURAL CONTRASTS =====")

    for first, second in (
        ("G-HDF", "G-HDF-Rewire"),
        ("G-HDF", "G-Seq"),
        ("G-HDF-Rewire", "G-Seq"),
        ("G-AST", "G-Seq"),
        ("G-AST-HDF", "G-AST"),
        ("G-AST-HDF", "G-HDF"),
        ("G-HDF", "G-AST")
    ):

        delta = (
            metrics[first]["macro_f1"]
            - metrics[second]["macro_f1"]
        )

        differences = (
            bootstrap[first]
            - bootstrap[second]
        )

        lo, hi = np.quantile(
            differences, [.025, .975]
        )

        contrasts.append({
            "first": first,
            "second": second,
            "macro_f1_difference":
                float(delta),
            "paired_95_percent_interval": [
                float(lo), float(hi)
            ]
        })

        print(
            f"{first} - {second}: "
            f"{delta:+.4f} "
            f"CI=[{lo:+.4f},{hi:+.4f}]"
        )

    dependencies = dependency_records()

    both_usable = []

    changed_either = []

    adds_beyond_ast = []

    for r in validation:

        docs = [
            dependencies[
                (
                    r["language"],
                    r[side + "_sha256"]
                )
            ]
            for side in ("left", "right")
        ]

        both_usable.append(
            all(bool(d["hdf_edges"]) for d in docs)
        )

        changed_either.append(
            any(
                d["rewiring"]["changed_edges"] > 0
                for d in docs
            )
        )

        adds_beyond_ast.append(
            any(
                len(d["hdf_edges"])
                > d["ast_hdf_overlap_edges"]
                for d in docs
            )
        )

    both_usable = np.asarray(both_usable)

    changed_either = np.asarray(changed_either)

    adds_beyond_ast = np.asarray(adds_beyond_ast)

    groups = {
        lang: np.asarray([
            r["language"] == lang
            for r in validation
        ])
        for lang in LANGUAGES
    }

    groups.update({
        "both_usable": both_usable,
        "not_both_usable": ~both_usable,
        "rewiring_changes_either": changed_either,
        "rewiring_changes_neither": ~changed_either,
        "hdf_adds_beyond_ast": adds_beyond_ast,
        "hdf_adds_no_edges_beyond_ast":
            ~adds_beyond_ast
    })

    subgroups = {}

    print("\n===== DESCRIPTIVE SUBGROUP ANALYSIS =====")

    for name, mask in groups.items():

        count = int(mask.sum())

        assert count > 0

        row = {
            "pairs": count,
            "models": {}
        }

        for mode, p in probabilities.items():

            row["models"][mode] = base.metrics(
                y[mask], p[mask]
            )

        subgroups[name] = row

        values = " ".join(
            f"{mode}="
            f"{row['models'][mode]['macro_f1']:.4f}"
            for mode in MODES
        )

        print(
            f"{name} n={count}: {values}"
        )

    save(
        root / "comparison.json",
        {
            "purpose":
                "matched_heuristic_dependency_ablation",
            "models": metrics,
            "contrasts": contrasts,
            "primary_contrast":
                "G-HDF minus G-HDF-Rewire",
            "training_pairs": N_TRAIN,
            "validation_pairs": N_VALIDATION,
            "validation_components": n_components,
            "training_seed": SEED,
            "bootstrap_replicates": 2000,
            "bootstrap_seed": 2026,
            "bootstrap_unit": "connected_component",
            "subgroups": subgroups,
            "individual_runs": summaries,
            "semantic_correctness_certified": False,
            "test_evaluated": False
        }
    )

    print("[PASS] All five graph conditions reconciled")
    print("[PASS] Identical model initialization")
    print("[PASS] Identical training and validation pairs")
    print("[PASS] Matched trainable parameter counts")
    print("[PASS] Prediction and checkpoint checksums")
    print("[PASS] Paired component-bootstrap comparisons")
    print("[PASS] No validation-based checkpoint selection")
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
            "compare"
        ),
        required=True
    )

    p.add_argument(
        "--worker",
        type=int,
        choices=(0, 1)
    )

    p.add_argument(
        "--output",
        type=Path
    )

    a = p.parse_args()

    if a.stage == "self-test":

        self_test()

    elif a.stage == "prepare":

        assert a.output is not None

        manifest(a.output)

        dependency_records()

        print("[PASS] Dependency cache fingerprint verified")

    elif a.stage == "worker":

        assert a.worker is not None
        assert a.output is not None

        worker(a.output, a.worker)

    else:

        assert a.output is not None

        compare(a.output)
