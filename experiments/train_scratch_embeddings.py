"""Matched random-frozen and trainable token embedding baselines."""

import hashlib
import json
import random
import re
import sys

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

import natural_split_pilot as natural
import controlled_leakage_pilot as base
import prepare_execution_calibration as prep


DIM = 128
HIDDEN = 128
VOCAB_LIMIT = 50000
MIN_FREQ = 2
TOKEN_LIMIT = 8192

BATCH = 128
EPOCHS = 20
PATIENCE = 5

LR = 3e-4
WD = 1e-4

SEEDS = [42, 123, 456, 789, 2026]

TOKEN_PATTERN = re.compile(
    r"\w+|[^\w\s]",
    re.UNICODE
)


def save(path, value):

    path.write_text(
        json.dumps(
            value, indent=2,
            sort_keys=True,
            allow_nan=False
        ) + "\n"
    )


def load(path):
    return json.loads(path.read_text())


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):

            h.update(block)

    return h.hexdigest()


def tokenize(text):

    tokens = TOKEN_PATTERN.findall(text)

    truncated = len(tokens) > TOKEN_LIMIT

    if truncated:

        half = TOKEN_LIMIT // 2

        tokens = tokens[:half] + tokens[-half:]

    return tokens, truncated


def prepare(root):

    cache = root / "cache"

    population = natural.load_all()[1]

    records = [
        r for r in population
        if r["fold_roles"][0] in (
            "train", "validation"
        )
    ]

    records.sort(
        key=lambda r: r["pair_id"]
    )

    assert len(records) == 31145

    assert Counter(
        r["fold_roles"][0] for r in records
    ) == {
        "train": 24895,
        "validation": 6250
    }

    sources, roles = (
        base.load_source_inventory()
    )

    documents = {}

    pair_rows = []

    train_hashes = set()
    val_hashes = set()

    for r in records:

        role = r["fold_roles"][0]

        pair = {
            "pair_id": r["pair_id"],
            "problem_id": r["problem_id"],
            "component_id": r["component_id"],
            "language": r["language"],
            "label": int(r["label"]),
            "role": role
        }

        assert pair["label"] == int(
            r["right_id"] == r["accepted_id"]
        )

        for side in ("left", "right"):

            h = r[side + "_sha256"]

            assert roles[h] == role

            if role == "train":

                train_hashes.add(h)

            else:

                val_hashes.add(h)

            if h not in documents:

                documents[h] = (
                    r, side, role
                )

            else:

                assert documents[h][2] == role

            pair[side + "_sha256"] = h

        pair_rows.append(pair)

    assert train_hashes.isdisjoint(val_hashes)

    assert len(documents) == len(
        train_hashes | val_hashes
    )

    print("Training documents:", len(train_hashes))
    print("Validation documents:", len(val_hashes))

    print("[PASS] No exact code overlap across roles")

    def source_tokens(h):

        r, side, role = documents[h]

        raw, _ = prep.source_bytes(
            r, side, sources
        )

        text = raw.decode(
            "utf-8", errors="strict"
        ).strip()

        assert hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest() == h

        return tokenize(text)

    print("===== FIT TRAINING-ONLY VOCABULARY =====")

    frequency = Counter()

    truncated_train = 0

    for i, h in enumerate(
        sorted(train_hashes), 1
    ):

        tokens, truncated = source_tokens(h)

        frequency.update(tokens)

        truncated_train += int(truncated)

        if i % 5000 == 0:

            print(
                f"Training documents: "
                f"{i}/{len(train_hashes)}",
                flush=True
            )

    candidates = [
        (token, n)
        for token, n in frequency.items()
        if n >= MIN_FREQ
    ]

    candidates.sort(
        key=lambda x: (-x[1], x[0])
    )

    vocab = {
        token: i + 1
        for i, (token, _) in enumerate(
            candidates[:VOCAB_LIMIT - 1]
        )
    }

    # Index zero is reserved for unknown tokens.

    size = len(vocab) + 1

    save(cache / "vocab.json", vocab)

    print("Vocabulary size:", size)

    print("[PASS] Vocabulary fitted on training code only")

    print("===== ENCODE DEVELOPMENT DOCUMENTS =====")

    hashes = sorted(documents)

    lookup = {
        h: i for i, h in enumerate(hashes)
    }

    encoded = []

    offsets = [0]

    token_counts = Counter()
    unknown_counts = Counter()
    truncation_counts = Counter()

    for i, h in enumerate(hashes, 1):

        tokens, truncated = source_tokens(h)

        role = documents[h][2]

        ids = np.fromiter(
            (
                vocab.get(token, 0)
                for token in tokens
            ),
            dtype=np.int32,
            count=len(tokens)
        )

        if not len(ids):

            ids = np.array(
                [0], dtype=np.int32
            )

        encoded.append(ids)

        offsets.append(
            offsets[-1] + len(ids)
        )

        token_counts[role] += len(ids)

        unknown_counts[role] += int(
            (ids == 0).sum()
        )

        truncation_counts[role] += int(
            truncated
        )

        if i % 5000 == 0:

            print(
                f"Encoded documents: "
                f"{i}/{len(hashes)}",
                flush=True
            )

    tokens = np.concatenate(encoded)

    offsets = np.asarray(
        offsets, dtype=np.int64
    )

    assert len(offsets) == len(hashes) + 1

    assert offsets[-1] == len(tokens)

    assert int(tokens.max()) < size

    pair_indices = np.asarray([
        [
            lookup[r["left_sha256"]],
            lookup[r["right_sha256"]]
        ]
        for r in pair_rows
    ], dtype=np.int64)

    np.save(
        cache / "tokens.npy", tokens
    )

    np.save(
        cache / "offsets.npy", offsets
    )

    np.save(
        cache / "pair_indices.npy",
        pair_indices
    )

    save(
        cache / "documents.json",
        hashes
    )

    with (
        cache / "pairs.jsonl"
    ).open("w") as f:

        for r in pair_rows:

            f.write(
                json.dumps(r) + "\n"
            )

    files = [
        "vocab.json",
        "tokens.npy",
        "offsets.npy",
        "pair_indices.npy",
        "documents.json",
        "pairs.jsonl"
    ]

    report = {
        "training_pairs": 24895,
        "validation_pairs": 6250,
        "training_documents": len(train_hashes),
        "validation_documents": len(val_hashes),
        "unique_documents": len(documents),
        "vocabulary_size": size,
        "vocabulary_fit_role": "train",
        "maximum_tokens_per_document":
            TOKEN_LIMIT,
        "tokenization": TOKEN_PATTERN.pattern,
        "token_counts": dict(token_counts),
        "unknown_token_counts":
            dict(unknown_counts),
        "truncated_documents":
            dict(truncation_counts),
        "exact_cross_role_overlap": 0,
        "file_hashes": {
            name: sha(cache / name)
            for name in files
        },
        "test_evaluated": False
    }

    assert truncated_train == (
        truncation_counts["train"]
    )

    save(cache / "summary.json", report)

    print(json.dumps(report, indent=2))

    print("[PASS] Scratch embedding cache prepared")


class ScratchModel(nn.Module):

    def __init__(self, vocab_size, learned):

        super().__init__()

        self.embedding = nn.EmbeddingBag(
            vocab_size,
            DIM,
            mode="mean",
            include_last_offset=True
        )

        nn.init.normal_(
            self.embedding.weight,
            mean=0.0,
            std=0.02
        )

        self.embedding.weight.requires_grad_(
            learned
        )

        self.scorer = nn.Sequential(
            nn.Linear(DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN, 1)
        )

    def forward(self, tokens, offsets):

        features = self.embedding(
            tokens, offsets
        )

        scores = self.scorer(
            features
        ).reshape(-1, 2)

        # Shared directional scoring:
        # positive logit favors right program.

        return scores[:, 1] - scores[:, 0]


def state_hash(model):

    h = hashlib.sha256()

    for name, value in (
        model.state_dict().items()
    ):

        h.update(name.encode())

        h.update(
            value.detach().cpu()
            .contiguous().numpy().tobytes()
        )

    return h.hexdigest()


def metric(y, p):

    pred = (p > 0.5).astype(int)

    correct = np.where(
        p == 0.5,
        0.5,
        pred == y
    )

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "tie_neutral_accuracy":
            float(correct.mean()),
        "macro_f1": float(
            f1_score(
                y, pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "ties": int((p == 0.5).sum())
    }


def train(root, seed, mode):

    assert mode in (
        "S-Frozen", "S-Learned"
    )

    torch.set_num_threads(4)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    cache = root / "cache"

    info = load(cache / "summary.json")

    for name, digest in (
        info["file_hashes"].items()
    ):

        assert sha(cache / name) == digest

    tokens = np.load(
        cache / "tokens.npy",
        mmap_mode="r"
    )

    offsets = np.load(
        cache / "offsets.npy",
        mmap_mode="r"
    )

    indices = np.load(
        cache / "pair_indices.npy"
    )

    records = [
        json.loads(line)
        for line in (
            cache / "pairs.jsonl"
        ).read_text().splitlines()
    ]

    assert len(records) == len(indices) == 31145

    y = np.asarray(
        [r["label"] for r in records],
        dtype=np.int64
    )

    train_ids = np.asarray([
        i for i, r in enumerate(records)
        if r["role"] == "train"
    ])

    val_ids = np.asarray([
        i for i, r in enumerate(records)
        if r["role"] == "validation"
    ])

    assert len(train_ids) == 24895
    assert len(val_ids) == 6250

    out = (
        root / "models"
        / f"seed_{seed}" / mode
    )

    out.mkdir(
        parents=True, exist_ok=False
    )

    model = ScratchModel(
        info["vocabulary_size"],
        learned=(mode == "S-Learned")
    ).to(device)

    initial_sha = state_hash(model)

    embedding_initial = hashlib.sha256(
        model.embedding.weight.detach()
        .cpu().numpy().tobytes()
    ).hexdigest()

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=LR,
        weight_decay=WD
    )

    criterion = nn.BCEWithLogitsLoss()

    rng = np.random.default_rng(seed)

    def tensor_batch(ids):

        docs = indices[ids].reshape(-1)

        pieces = [
            tokens[offsets[d]:offsets[d+1]]
            for d in docs
        ]

        lengths = np.asarray(
            [len(x) for x in pieces],
            dtype=np.int64
        )

        starts = np.concatenate([
            np.zeros(1, dtype=np.int64),
            np.cumsum(lengths)
        ])

        flattened = np.concatenate(
            pieces
        ).astype(
            np.int64, copy=False
        )

        return (
            torch.from_numpy(
                flattened
            ).to(device),

            torch.from_numpy(
                starts
            ).to(device)
        )

    @torch.no_grad()
    def evaluate(ids):

        model.eval()

        predictions = []

        for i in range(
            0, len(ids), BATCH
        ):

            batch = ids[i:i+BATCH]

            t, o = tensor_batch(batch)

            probability = torch.sigmoid(
                model(t, o)
            )

            predictions.append(
                probability.cpu().numpy()
            )

        return np.concatenate(
            predictions
        )

    best = -1.0
    best_epoch = None
    stale = 0

    history = []

    checkpoint = out / "best_model.pt"

    print(
        f"Model={mode} Seed={seed} "
        f"Parameters={parameters} "
        f"Trainable={trainable}",
        flush=True
    )

    for epoch in range(1, EPOCHS + 1):

        model.train()

        order = rng.permutation(train_ids)

        loss_sum = 0.0
        examples = 0

        for i in range(
            0, len(order), BATCH
        ):

            batch = order[i:i+BATCH]

            t, o = tensor_batch(batch)

            target = torch.from_numpy(
                y[batch].astype(np.float32)
            ).to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = model(t, o)

            loss = criterion(
                logits, target
            )

            assert torch.isfinite(loss)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            loss_sum += float(
                loss.detach().item()
            ) * len(batch)

            examples += len(batch)

        assert examples == 24895

        probability = evaluate(val_ids)

        result = metric(
            y[val_ids], probability
        )

        row = {
            "epoch": epoch,
            "train_loss":
                loss_sum / examples,
            "validation": result
        }

        history.append(row)

        save(
            out / "history.json",
            history
        )

        print(
            f"Seed={seed} {mode} "
            f"Epoch={epoch:02d} "
            f"Loss={row['train_loss']:.6f} "
            f"ValF1={result['macro_f1']:.6f} "
            f"AUC={result['roc_auc']:.6f}",
            flush=True
        )

        if result["macro_f1"] > best:

            best = result["macro_f1"]

            best_epoch = epoch

            stale = 0

            torch.save(
                model.state_dict(),
                checkpoint
            )

        else:

            stale += 1

        if stale >= PATIENCE:
            break

    assert best_epoch is not None

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=device
        )
    )

    p = evaluate(val_ids)

    result = metric(y[val_ids], p)

    assert abs(
        result["macro_f1"] - best
    ) < 1e-5

    # Verify antisymmetry at evaluation time.

    swapped_errors = []

    model.eval()

    with torch.no_grad():

        for i in range(
            0, len(val_ids), BATCH
        ):

            batch = val_ids[i:i+BATCH]

            original = indices[
                batch
            ].copy()

            t, o = tensor_batch(batch)

            a = model(t, o)

            indices[batch] = (
                original[:, ::-1]
            )

            t, o = tensor_batch(batch)

            b = model(t, o)

            indices[batch] = original

            swapped_errors.append(
                float(
                    (a+b).abs().max().item()
                )
            )

    max_swap_error = max(swapped_errors)

    assert max_swap_error < 1e-5

    embedding_final = hashlib.sha256(
        model.embedding.weight.detach()
        .cpu().numpy().tobytes()
    ).hexdigest()

    if mode == "S-Frozen":

        assert embedding_initial == (
            embedding_final
        )

    else:

        assert embedding_initial != (
            embedding_final
        )

    prediction_path = (
        out / "validation_predictions.jsonl"
    )

    with prediction_path.open("w") as f:

        for i, idx in enumerate(val_ids):

            record = records[idx]

            row = {
                k: record[k]
                for k in (
                    "pair_id",
                    "problem_id",
                    "component_id",
                    "language",
                    "label",
                    "role"
                )
            }

            row.update({
                "probability_right_accepted":
                    float(p[i]),
                "prediction":
                    int(p[i] > 0.5)
            })

            f.write(
                json.dumps(row) + "\n"
            )

    language_metrics = {}

    languages = np.asarray([
        records[i]["language"]
        for i in val_ids
    ])

    for language in sorted(set(languages)):

        mask = languages == language

        language_metrics[language] = (
            metric(
                y[val_ids][mask],
                p[mask]
            )
        )

    report = {
        "model": mode,
        "seed": seed,
        "initialization_sha256": initial_sha,
        "embedding_initial_sha256":
            embedding_initial,
        "embedding_final_sha256":
            embedding_final,
        "parameters": parameters,
        "trainable_parameters": trainable,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "validation": result,
        "by_language": language_metrics,
        "antisymmetry_max_logit_error":
            max_swap_error,
        "prediction_sha256":
            sha(prediction_path),
        "checkpoint_sha256":
            sha(checkpoint),
        "training_pairs": 24895,
        "validation_pairs": 6250,
        "vocabulary_fit_role": "train",
        "pretrained_weights_used": False,
        "test_evaluated": False,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "deterministic_cuda_guaranteed": False,
        "hyperparameters": {
            "dimension": DIM,
            "hidden": HIDDEN,
            "batch_size": BATCH,
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LR,
            "weight_decay": WD
        }
    }

    save(out / "summary.json", report)

    print(json.dumps(report, indent=2))

    print(
        f"[PASS] {mode} seed={seed} completed"
    )


def compare(root):

    reports = {}

    for mode in (
        "S-Frozen", "S-Learned"
    ):

        reports[mode] = []

        for seed in SEEDS:

            directory = (
                root / "models"
                / f"seed_{seed}" / mode
            )

            report = load(
                directory / "summary.json"
            )

            assert report["seed"] == seed
            assert report["model"] == mode

            assert not report[
                "test_evaluated"
            ]

            assert report["prediction_sha256"] == sha(
                directory /
                "validation_predictions.jsonl"
            )

            reports[mode].append(report)

    for a, b in zip(
        reports["S-Frozen"],
        reports["S-Learned"]
    ):

        assert a["seed"] == b["seed"]

        assert a["initialization_sha256"] == (
            b["initialization_sha256"]
        )

        assert a["parameters"] == b["parameters"]

        assert a["embedding_initial_sha256"] == (
            b["embedding_initial_sha256"]
        )

    print(
        "[PASS] Identical initialization within all seeds"
    )

    def describe(values):

        x = np.asarray(
            values, dtype=np.float64
        )

        return {
            "mean": float(x.mean()),
            "sample_sd": float(
                x.std(ddof=1)
            ),
            "min": float(x.min()),
            "max": float(x.max()),
            "values": x.tolist()
        }

    summary = {}

    for mode, runs in reports.items():

        summary[mode] = {
            name: describe([
                r["validation"][name]
                for r in runs
            ])
            for name in (
                "accuracy",
                "tie_neutral_accuracy",
                "macro_f1",
                "roc_auc"
            )
        }

    paired = {}

    for name in (
        "accuracy",
        "tie_neutral_accuracy",
        "macro_f1",
        "roc_auc"
    ):

        a = summary[
            "S-Frozen"
        ][name]["values"]

        b = summary[
            "S-Learned"
        ][name]["values"]

        paired[name] = describe(
            np.asarray(b) - np.asarray(a)
        )

    print("\n===== FIVE-SEED MODEL COMPARISON =====")

    for mode, metrics in summary.items():

        print("\n", mode)

        for name, result in metrics.items():

            print(
                f"{name:24s} "
                f"{result['mean']:.6f} "
                f"+/- {result['sample_sd']:.6f}"
            )

    print("\n===== LEARNED MINUS FROZEN =====")

    for name, result in paired.items():

        print(
            f"{name:24s} "
            f"{result['mean']:+.6f} "
            f"+/- {result['sample_sd']:.6f}"
        )

        print(
            "Seed deltas:",
            result["values"]
        )

    save(
        root / "comparison.json",
        {
            "models": summary,
            "paired_seed_differences": paired,
            "individual_runs": reports,
            "completed_runs": 10,
            "training_pairs": 24895,
            "validation_pairs": 6250,
            "seeds": SEEDS,
            "pretrained_weights_used": False,
            "test_evaluated": False
        }
    )

    print("[PASS] All ten training runs reconciled")
    print("[PASS] No held-out test evaluation")
    print("Output:", root)


if __name__ == "__main__":

    action = sys.argv[1]

    root = Path(sys.argv[2])

    if action == "prepare":

        prepare(root)

    elif action == "train":

        train(
            root,
            int(sys.argv[3]),
            sys.argv[4]
        )

    elif action == "compare":

        compare(root)

    else:

        raise ValueError(action)
