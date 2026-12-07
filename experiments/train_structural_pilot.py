"""Matched structural graph-attention development experiments."""
import os as _pairwise_os

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch_geometric.nn import GATConv, global_add_pool
from torch_geometric.utils import softmax

import train_pairwise_pilot as pilot
import diagnose_pairwise_pilot as diag


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

GRAPH = AUDIT / "structural_cache_fold0_20261205_191304"

MODES = {
    "G-AST": ("ast", False),
    "G-Rewire": ("rewired", False),
    "G-Seq": ("sequential", False),
    "G-Self": ("self", False)
}

HIDDEN = 128
DIM = 768
BATCH_SIZE = 64


class StructuralModel(nn.Module):

    def __init__(self, aggregation, specification=False):

        super().__init__()

        assert not specification
        assert aggregation in {
            "ast", "rewired", "sequential", "self"
        }

        self.aggregation = aggregation
        self.specification = False

        self.projection = nn.Sequential(
            nn.Linear(DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU()
        )

        self.layers = nn.ModuleList([
            GATConv(
                HIDDEN,
                HIDDEN // 4,
                heads=4,
                concat=True,
                dropout=0.1,
                add_self_loops=True
            )
            for _ in range(2)
        ])

        self.norms = nn.ModuleList([
            nn.LayerNorm(HIDDEN)
            for _ in range(2)
        ])

        self.dropout = nn.Dropout(0.1)

        self.pool_gate = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN // 2),
            nn.Tanh(),
            nn.Linear(HIDDEN // 2, 1)
        )

        self.scorer = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN, 1)
        )

    def encode(self, x, counts, edges, assignment, size):

        h = self.projection(x)

        for layer, norm in zip(
            self.layers, self.norms
        ):

            residual = h

            h = layer(h, edges)
            h = torch.nn.functional.elu(h)
            h = norm(h)
            h = residual + self.dropout(h)

        # Token-count-aware normalized attention.
        # Normalization is performed within each graph.
        logits = (
            self.pool_gate(h).squeeze(-1)
            + counts.float().log()
        )

        weights = softmax(
            logits,
            assignment,
            num_nodes=size
        )

        pooled = global_add_pool(
            h * weights.unsqueeze(-1),
            assignment,
            size=size
        )

        return pooled

    def forward(
        self, x, counts, edges, assignment, size
    ):

        assert size % 2 == 0

        pooled = self.encode(
            x, counts, edges, assignment, size
        )

        scores = self.scorer(
            pooled
        ).squeeze(-1)

        half = size // 2

        return scores[half:] - scores[:half]


def undirected(edges):

    if not edges:

        return np.empty(
            (2, 0), dtype=np.int64
        )

    a = np.asarray(
        edges, dtype=np.int64
    ).reshape(-1, 2)

    b = np.concatenate([
        a, a[:, ::-1]
    ], axis=0)

    return b.T.copy()


def make_edges(n, real, rewired):

    sequential = [
        (i, i + 1)
        for i in range(n - 1)
    ]

    real = [
        tuple(e) for e in real
    ]

    rewired = [
        tuple(e) for e in rewired
    ]

    return {
        "ast": undirected(
            sequential + real
        ),
        "rewired": undirected(
            sequential + rewired
        ),
        "sequential": undirected(
            sequential
        ),
        "self": np.empty(
            (2, 0), dtype=np.int64
        )
    }


class GraphStore:

    def __init__(self, root, device):

        self.device = device

        summary = pilot.load(
            root / "summary.json"
        )

        assert summary["status"] == (
            "verified_structural_development_cache"
        )

        assert summary["degree_preservation_verified"]
        assert summary["complete_token_coverage"]
        assert not summary["population_changed"]
        assert not summary["test_encoded"]
        assert not summary["test_parsed"]
        assert not summary["test_evaluated"]

        assert summary["totals"]["nodes"] == 2602970
        assert summary["totals"]["documents"] == 62263

        total = summary["totals"]["nodes"]

        self.features = torch.empty(
            (total, DIM),
            dtype=torch.float32,
            device=device
        )

        self.counts = torch.empty(
            total,
            dtype=torch.int32,
            device=device
        )

        self.lookup = {}
        self.docs = []
        self.ranges = []
        self.edges = []

        base = 0

        for report in summary["shards"]:

            shard = report["shard"]

            path = root / f"shard_{shard}"

            assert report == pilot.load(
                path / "summary.json"
            )

            for name, expected in report[
                "file_hashes"
            ].items():

                assert pilot.sha(
                    path / name
                ) == expected, name

            features = np.load(
                path / "node_features.npy",
                mmap_mode="r",
                allow_pickle=False
            )

            counts = np.load(
                path / "node_token_counts.npy",
                mmap_mode="r",
                allow_pickle=False
            )

            assert features.shape == (
                len(counts), DIM
            )

            # Copy in blocks to limit temporary memory.
            for start in range(
                0, len(counts), 65536
            ):

                end = min(
                    start + 65536, len(counts)
                )

                self.features[
                    base+start:base+end
                ].copy_(
                    torch.from_numpy(
                        np.array(features[start:end])
                    )
                )

                self.counts[
                    base+start:base+end
                ].copy_(
                    torch.from_numpy(
                        np.array(counts[start:end])
                    )
                )

            for d in pilot.rows(
                path / "graphs.jsonl"
            ):

                key = d["document_id"]

                assert key not in self.lookup

                assert d["role"] in (
                    "train", "validation"
                )

                a = d["node_start"]
                b = d["node_end"]

                n = b - a

                assert 1 <= n <= 546

                assert int(
                    counts[a:b].sum()
                ) == d["content_tokens"]

                self.lookup[key] = len(self.docs)

                self.docs.append(d)

                self.ranges.append(
                    (base + a, base + b)
                )

                self.edges.append(make_edges(
                    n,
                    d["ast_edges"],
                    d["rewired_ast_edges"]
                ))

            base += len(counts)

            print(
                "[PASS] Verified graph shard", shard,
                flush=True
            )

        assert base == total
        assert len(self.docs) == 62263

        print(
            "GPU node-feature cache GiB:",
            self.features.numel()
            * self.features.element_size()
            / 1024**3,
            flush=True
        )

    def batch(self, indices, mode):

        graph_ids = indices.cpu().tolist()

        positions = []
        assignments = []
        edges = []

        offset = 0

        for i, g in enumerate(graph_ids):

            a, b = self.ranges[g]
            n = b - a

            positions.append(
                np.arange(a, b, dtype=np.int64)
            )

            assignments.append(
                np.full(
                    n, i, dtype=np.int64
                )
            )

            e = self.edges[g][mode]

            if e.shape[1]:

                edges.append(e + offset)

            offset += n

        pos = torch.as_tensor(
            np.concatenate(positions),
            device=self.device
        )

        assignment = torch.as_tensor(
            np.concatenate(assignments),
            device=self.device
        )

        edge_index = torch.as_tensor(
            np.concatenate(edges, axis=1)
            if edges else np.empty(
                (2, 0), dtype=np.int64
            ),
            device=self.device
        )

        return (
            self.features[pos],
            self.counts[pos],
            edge_index,
            assignment,
            len(graph_ids)
        )


def forward_indices(
    model, store, unused_counts, ids, swap=False
):

    left, right = ids.unbind(dim=1)

    if swap:
        left, right = right, left

    packed = torch.cat([
        left, right
    ])

    return model(*store.batch(
        packed, model.aggregation
    ))


def self_test():

    pilot.seed_everything(pilot.SEED)

    a = torch.randn(3, DIM)
    b = torch.randn(4, DIM)
    extra = torch.randn(5, DIM)

    ac = torch.tensor([15, 15, 6])
    bc = torch.tensor([15, 15, 15, 4])
    ec = torch.tensor([15, 15, 15, 15, 3])

    ae = make_edges(
        3, [(0, 2)], [(0, 2)]
    )

    be = make_edges(
        4, [(0, 2)], [(1, 3)]
    )

    ee = make_edges(
        5, [(0, 4)], [(0, 4)]
    )

    def pack(graphs, mode):

        values = []
        counts = []
        edges = []
        batches = []

        base = 0

        for i, (x, c, e) in enumerate(graphs):

            values.append(x)
            counts.append(c)

            batches.append(torch.full(
                (len(x),), i, dtype=torch.long
            ))

            edges.append(
                torch.from_numpy(e[mode]) + base
            )

            base += len(x)

        return (
            torch.cat(values),
            torch.cat(counts),
            torch.cat(edges, dim=1),
            torch.cat(batches),
            len(graphs)
        )

    parameters = set()

    for name, config in MODES.items():

        model = StructuralModel(*config).eval()
        mode = model.aggregation

        aa = (a, ac, ae)
        bb = (b, bc, be)
        zz = (extra, ec, ee)

        with torch.no_grad():

            original = model(*pack(
                [aa, bb], mode
            ))

            reversed_value = model(*pack(
                [bb, aa], mode
            ))

            identical = model(*pack(
                [aa, aa], mode
            ))

            assert torch.allclose(
                original,
                -reversed_value,
                atol=1e-6,
                rtol=0
            )

            assert torch.allclose(
                identical,
                torch.zeros_like(identical),
                atol=1e-6,
                rtol=0
            )

            # Add unrelated graphs to the batch.
            # Pair A/B must retain its prediction.
            expanded = model(*pack(
                [aa, zz, bb, zz], mode
            ))

            assert torch.allclose(
                original,
                expanded[:1],
                atol=1e-5,
                rtol=0
            )

            single = model.encode(
                *pack([aa], mode)
            )

            mixed = model.encode(
                *pack([aa, bb, zz], mode)
            )

            assert torch.allclose(
                single,
                mixed[:1],
                atol=1e-5,
                rtol=0
            )

        model.train()

        value = model(*pack(
            [aa, bb], mode
        ))

        loss = (
            nn.functional
            .binary_cross_entropy_with_logits(
                value, torch.ones_like(value)
            )
        )

        loss.backward()

        assert all(
            torch.isfinite(p.grad).all()
            for p in model.parameters()
            if p.grad is not None
        )

        parameters.add(sum(
            p.numel()
            for p in model.parameters()
        ))

        print(
            f"[PASS] {name}: swap, identical-input, "
            "batch invariance and finite gradients"
        )

    assert len(parameters) == 1

    print(
        "[PASS] Identical structural model parameters:",
        parameters.pop()
    )


def load_data(device):

    store = GraphStore(GRAPH, device)

    ds = pilot.load(
        pilot.DATASET / "summary.json"
    )

    path = pilot.DATASET / "pairs_k1.jsonl"

    assert pilot.sha(path) == (
        ds["file_hashes"][path.name]
    )

    assert pilot.sha(path) == (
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

    used = set()
    skipped = 0

    for r in pilot.rows(path):

        role = r["fold_roles"][0]

        if role == "test":

            skipped += 1
            continue

        keys = [
            "code:" + r["left_sha256"],
            "code:" + r["right_sha256"]
        ]

        ids = [
            store.lookup[k] for k in keys
        ]

        for side, i in zip(
            ("left", "right"), ids
        ):

            d = store.docs[i]

            assert d["role"] == role

            assert d["language"] == r["language"]

            assert d["content_tokens"] + 2 == (
                r[side + "_tokens"]
            )

        used.update(keys)

        records[role].append(r)
        indices[role].append(ids)

    assert used == set(store.lookup)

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

    print("[PASS] Complete pair-to-graph alignment")
    print("[PASS] Original validation population preserved")
    print("[PASS] Held-out test population excluded")

    return store, None, arrays, records


def train(names, output):

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    torch.backends.cuda.matmul.allow_tf32 = False

    # Reuse the existing validated training loop.
    # Overrides are local to this process.
    pilot.CONFIGS = MODES.copy()
    pilot.PairwiseModel = StructuralModel
    pilot.forward_indices = forward_indices
    pilot.CACHE = GRAPH
    pilot.BATCH = BATCH_SIZE

    data = load_data(device)

    for name in names:

        pilot.train(
            name, output, device, data
        )

        path = output / name / "summary.json"

        s = pilot.load(path)

        s["encoder"] = (
            "frozen_graphcodebert_token_blocks"
        )

        s["graph_representation"] = (
            "ast_projected_token_blocks"
        )

        s["graph_cache_sha256"] = pilot.sha(
            GRAPH / "summary.json"
        )

        s["structural_script_sha256"] = (
            pilot.sha(Path(__file__))
        )

        s["block_content_tokens"] = 15
        s["graph_attention_layers"] = 2

        s["pooling"] = (
            "token_count_aware_attention_sum"
        )

        pilot.save(path, s)

        print(
            "[PASS] Structural model completed", name,
            flush=True
        )


def compare(output):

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
    summaries = {}

    conditions = {
        "TFIDF": diag.TFIDF,
        "M1": diag.RUN / "M1",
        **{
            name: output / name
            for name in MODES
        }
    }

    for name, root in conditions.items():

        p, s = diag.read_predictions(
            root, records
        )

        for filename, expected in s[
            "file_hashes"
        ].items():

            assert pilot.sha(
                root / filename
            ) == expected

        predictions[name] = p
        summaries[name] = s

        if name in MODES:

            assert s["graph_cache_sha256"] == (
                pilot.sha(
                    GRAPH / "summary.json"
                )
            )

            assert s["aggregation"] == (
                MODES[name][0]
            )

            assert s["batch_size"] == BATCH_SIZE

            assert s["specification"] is False

    for name in MODES:

        for field in (
            "seed", "fold", "reuse_limit",
            "trainable_parameters",
            "batch_size", "learning_rate",
            "weight_decay",
            "early_stopping_patience",
            "training_pairs", "validation_pairs"
        ):

            assert summaries[name][field] == (
                summaries["G-AST"][field]
            ), field

    graph_records = {}

    graph_summary = pilot.load(
        GRAPH / "summary.json"
    )

    for report in graph_summary["shards"]:

        path = (
            GRAPH / f"shard_{report['shard']}"
            / "graphs.jsonl"
        )

        assert pilot.sha(path) == (
            report["file_hashes"]["graphs.jsonl"]
        )

        for d in pilot.rows(path):

            key = d["document_id"]

            assert key not in graph_records

            graph_records[key] = d

    clean = []
    changed = []

    for r in records:

        a = graph_records[
            "code:" + r["left_sha256"]
        ]

        b = graph_records[
            "code:" + r["right_sha256"]
        ]

        assert a["role"] == b["role"] == "validation"

        clean.append(
            not a["parser_has_error"]
            and not b["parser_has_error"]
        )

        changed.append(
            a["rewiring"]["changed_edges"] > 0
            or b["rewiring"]["changed_edges"] > 0
        )

    clean = np.asarray(clean)
    changed = np.asarray(changed)

    assert int(clean.sum()) == 5291

    metrics = {
        name: pilot.metrics(y, p)
        for name, p in predictions.items()
    }

    samples, n_components = diag.bootstrap(
        y, predictions, components
    )

    contrasts = [
        ("G-AST", "G-Rewire"),
        ("G-AST", "G-Seq"),
        ("G-Rewire", "G-Seq"),
        ("G-Seq", "G-Self"),
        ("G-AST", "G-Self"),
        ("G-AST", "TFIDF"),
        ("G-AST", "M1")
    ]

    effects = {}

    for a, b in contrasts:

        lo, hi = np.quantile(
            samples[a] - samples[b],
            [0.025, 0.975]
        )

        effects[a + "_minus_" + b] = {
            "macro_f1_difference": (
                metrics[a]["macro_f1"]
                - metrics[b]["macro_f1"]
            ),
            "bootstrap_95_percent_interval": [
                float(lo), float(hi)
            ]
        }

    subgroups = {}

    for name, mask in (
        ("both_clean", clean),
        ("at_least_one_parser_anomaly", ~clean),
        ("rewiring_changes_either_graph", changed),
        ("rewiring_changes_neither_graph", ~changed)
    ):

        assert mask.any()

        subgroups[name] = {
            "pairs": int(mask.sum()),
            "metrics": {
                model: pilot.metrics(
                    y[mask], p[mask]
                )
                for model, p in predictions.items()
            }
        }

    report = {
        "purpose": "exploratory_structural_control",
        "fold": 0,
        "reuse_limit": 1,
        "training_seed": pilot.SEED,
        "validation_pairs": len(y),
        "validation_components": n_components,
        "bootstrap_replicates":
            diag.BOOTSTRAP_REPLICATES,
        "graph_cache_sha256":
            pilot.sha(GRAPH / "summary.json"),
        "matched_graph_parameter_counts": True,
        "metrics": metrics,
        "paired_contrasts": effects,
        "subgroups": subgroups,
        "test_evaluated": False
    }

    pilot.save(
        output / "comparison.json",
        report
    )

    print("\n===== STRUCTURAL MODEL COMPARISON =====")

    for name, r in metrics.items():

        print(
            f"{name:12s} "
            f"Acc={r['accuracy']:.4f} "
            f"F1={r['macro_f1']:.4f} "
            f"AUC={r['roc_auc']:.4f}"
        )

    print("\n===== PAIRED STRUCTURAL CONTRASTS =====")

    for name, r in effects.items():

        lo, hi = r[
            "bootstrap_95_percent_interval"
        ]

        print(
            f"{name:30s} "
            f"delta={r['macro_f1_difference']:+.4f} "
            f"CI=[{lo:+.4f}, {hi:+.4f}]"
        )

    print("\n===== STRUCTURAL SUBGROUPS =====")

    for group, result in subgroups.items():

        print(
            group,
            "pairs:", result["pairs"]
        )

        for name, r in result["metrics"].items():

            print(
                name,
                "F1:", round(r["macro_f1"], 4)
            )

    print("[PASS] Identical graph model parameter counts")
    print("[PASS] Independent retraining of each condition")
    print("[PASS] All validation predictions reconciled")
    print("[PASS] Component-level bootstrap completed")
    print("[PASS] Parser and rewiring subgroups reconciled")
    print("[PASS] No held-out test evaluation")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--self-test", action="store_true")
    p.add_argument("--compare", action="store_true")

    p.add_argument(
        "--models",
        nargs="+",
        choices=list(MODES)
    )

    p.add_argument("--output", type=Path)

    args = p.parse_args()

    if args.self_test:

        self_test()

    elif args.compare:

        compare(args.output)

    else:

        assert args.models and args.output

        train(args.models, args.output)
