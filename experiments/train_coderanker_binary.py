"""CodeRanker-Binary: paper-based adaptation to CodeNet.

Reference:
Inala et al., Fault-Aware Neural Code Rankers,
NeurIPS 2022.
https://arxiv.org/abs/2206.03865

Pointwise specification-program classification,
followed by two-candidate ranking.
"""
import os as _pairwise_os

import hashlib
import json
import math
import random
import re
import sys

from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch.nn import functional as F

from huggingface_hub import snapshot_download

from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

import natural_split_pilot as natural
import controlled_leakage_pilot as base
import prepare_execution_calibration as prep


MODEL = "microsoft/codebert-base"

SPEC = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/problem_descriptions')
)

MAX_LENGTH = 512

BATCH = 8
ACCUMULATION = 4

EPOCHS = 3
LR = 2e-5
WD = 0.01

SEEDS = [42, 123]


def load(path):

    return json.loads(path.read_text())


def save(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False
        ) + "\n"
    )


def file_sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):

            h.update(block)

    return h.hexdigest()


class DescriptionParser(HTMLParser):

    def __init__(self):

        super().__init__(convert_charrefs=True)

        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):

        if tag in ("script", "style"):

            self.hidden += 1

        if tag in (
            "p", "div", "br", "pre", "li",
            "h1", "h2", "h3", "tr"
        ):

            self.parts.append("\n")

    def handle_endtag(self, tag):

        if tag in ("script", "style"):

            self.hidden = max(
                0, self.hidden - 1
            )

        if tag in (
            "p", "div", "pre", "li", "tr"
        ):

            self.parts.append("\n")

    def handle_data(self, data):

        if not self.hidden:

            self.parts.append(data)

    def text(self):

        return re.sub(
            r"\n{3,}",
            "\n\n",
            "".join(self.parts)
        ).strip()


def prepare(root):

    cache = root / "cache"

    print("===== RESOLVE CODEBERT CHECKPOINT =====")

    allowed = [
        "config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "model.safetensors",
        "pytorch_model.bin"
    ]

    try:

        local = snapshot_download(
            repo_id=MODEL,
            local_files_only=True,
            allow_patterns=allowed
        )

        p = Path(local)

        if not (
            (p / "model.safetensors").exists()
            or (p / "pytorch_model.bin").exists()
        ):

            raise FileNotFoundError(
                "Cached checkpoint incomplete"
            )

    except Exception:

        local = snapshot_download(
            repo_id=MODEL,
            allow_patterns=allowed
        )

    model_path = Path(local)

    assert (model_path / "config.json").is_file()

    model_files = {
        p.name: file_sha(p)
        for p in model_path.iterdir()
        if p.is_file()
    }

    checkpoint = {
        "repository": MODEL,
        "snapshot": str(model_path),
        "revision": model_path.name,
        "file_hashes": model_files
    }

    save(
        cache / "checkpoint.json",
        checkpoint
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False
    )

    print(
        "Model revision:",
        checkpoint["revision"]
    )

    print("===== LOAD DEVELOPMENT POPULATION =====")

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

    assert Counter(
        r["fold_roles"][0]
        for r in records
    ) == {
        "train": 24895,
        "validation": 6250
    }

    assert len({
        r["pair_id"] for r in records
    }) == 31145

    sources, roles = (
        base.load_source_inventory()
    )

    descriptions = {}

    spec_inventory = {}

    print("===== PREPARE TASK SPECIFICATIONS =====")

    for pid in sorted({
        r["problem_id"] for r in records
    }):

        path = SPEC / f"{pid}.html"

        if path.is_file():

            raw = path.read_bytes()

            parser = DescriptionParser()

            parser.feed(
                raw.decode(
                    "utf-8",
                    errors="replace"
                )
            )

            parser.close()

            text = parser.text()

            original_sha = hashlib.sha256(
                raw
            ).hexdigest()

        else:

            text = ""
            original_sha = None

        descriptions[pid] = tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False
        )

        spec_inventory[pid] = {
            "original_html_sha256":
                original_sha,
            "description_text_sha256":
                hashlib.sha256(
                    text.encode()
                ).hexdigest(),
            "tokens": len(descriptions[pid]),
            "available": bool(text)
        }

    save(
        cache / "specifications.json",
        spec_inventory
    )

    special = tokenizer.num_special_tokens_to_add(
        pair=True
    )

    budget = MAX_LENGTH - special

    assert budget > 0

    pad = tokenizer.pad_token_id

    assert pad is not None

    n = 2 * len(records)

    input_ids = np.full(
        (n, MAX_LENGTH),
        pad,
        dtype=np.int32
    )

    lengths = np.zeros(
        n, dtype=np.int32
    )

    labels = np.zeros(
        n, dtype=np.int64
    )

    pair_rows = []

    truncation = Counter()

    train_hashes = set()
    val_hashes = set()

    print("===== TOKENIZE SPECIFICATION AND CODE =====")

    for i, r in enumerate(records):

        role = r["fold_roles"][0]

        pid = r["problem_id"]

        label = int(r["label"])

        assert label == int(
            r["right_id"] == r["accepted_id"]
        )

        pair_rows.append({
            "pair_id": r["pair_id"],
            "problem_id": pid,
            "component_id": r["component_id"],
            "language": r["language"],
            "label": label,
            "role": role,
            "left_sha256": r["left_sha256"],
            "right_sha256": r["right_sha256"]
        })

        for j, side in enumerate(
            ("left", "right")
        ):

            idx = 2*i+j

            h = r[side + "_sha256"]

            assert roles[h] == role

            if role == "train":
                train_hashes.add(h)
            else:
                val_hashes.add(h)

            raw, _ = prep.source_bytes(
                r, side, sources
            )

            code = raw.decode(
                "utf-8",
                errors="strict"
            ).strip()

            assert hashlib.sha256(
                code.encode()
            ).hexdigest() == h

            spec_tokens = descriptions[pid]

            code_tokens = tokenizer.encode(
                code,
                add_special_tokens=False,
                truncation=False
            )

            a = len(spec_tokens)
            b = len(code_tokens)

            # Explicit longest-first truncation.

            while a+b > budget:

                if a > b:
                    a -= 1
                else:
                    b -= 1

            truncation[
                role + ":program_contexts"
            ] += 1

            truncation[
                role + ":specification_truncated"
            ] += int(a < len(spec_tokens))

            truncation[
                role + ":code_truncated"
            ] += int(b < len(code_tokens))

            truncation[
                role + ":missing_specification"
            ] += int(not spec_tokens)

            ids = tokenizer.build_inputs_with_special_tokens(
                spec_tokens[:a],
                code_tokens[:b]
            )

            assert 0 < len(ids) <= MAX_LENGTH

            input_ids[
                idx, :len(ids)
            ] = ids

            lengths[idx] = len(ids)

            accepted = int(
                r[side + "_id"]
                == r["accepted_id"]
            )

            labels[idx] = accepted

        assert labels[2*i] + labels[2*i+1] == 1

        if (i+1) % 2500 == 0:

            print(
                f"Encoded pairs: {i+1}/31145",
                flush=True
            )

    assert train_hashes.isdisjoint(val_hashes)

    assert len(train_hashes) == 49767
    assert len(val_hashes) == 12496

    assert n == 62290

    assert labels.sum() == 31145

    assert lengths.min() > 0

    np.save(
        cache / "input_ids.npy",
        input_ids
    )

    np.save(
        cache / "lengths.npy",
        lengths
    )

    np.save(
        cache / "labels.npy",
        labels
    )

    with (cache / "pairs.jsonl").open("w") as f:

        for r in pair_rows:

            f.write(json.dumps(r) + "\n")

    files = [
        "checkpoint.json",
        "specifications.json",
        "input_ids.npy",
        "lengths.npy",
        "labels.npy",
        "pairs.jsonl"
    ]

    report = {
        "model": MODEL,
        "revision": checkpoint["revision"],
        "training_pairs": 24895,
        "validation_pairs": 6250,
        "training_contexts": 49790,
        "validation_contexts": 12500,
        "training_unique_code": len(train_hashes),
        "validation_unique_code": len(val_hashes),
        "exact_cross_partition_overlap": 0,
        "maximum_sequence_length": MAX_LENGTH,
        "truncation_policy": "longest_first_prefix",
        "specification_source":
            "original_CodeNet_HTML_text",
        "distinct_problems": len(descriptions),
        "truncation_counts": dict(truncation),
        "file_hashes": {
            name: file_sha(cache / name)
            for name in files
        },
        "test_evaluated": False
    }

    save(cache / "summary.json", report)

    print(json.dumps(report, indent=2))

    print("[PASS] CodeRanker input cache prepared")
    print("[PASS] Original pair orientation verified")
    print("[PASS] No exact cross-partition overlap")
    print("[PASS] No held-out test inputs encoded")


class CodeRankerBinary(nn.Module):

    def __init__(self, model_path):

        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False
        )

        self.classifier = nn.Linear(
            self.encoder.config.hidden_size,
            2
        )

        nn.init.normal_(
            self.classifier.weight,
            std=self.encoder.config.initializer_range
        )

        nn.init.zeros_(
            self.classifier.bias
        )

    def forward(self, ids, mask):

        hidden = self.encoder(
            input_ids=ids,
            attention_mask=mask,
            return_dict=True
        ).last_hidden_state

        return self.classifier(
            hidden[:, 0, :]
        )


def pair_metrics(y, p):

    pred = (p > 0.5).astype(np.int64)

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "tie_neutral_accuracy": float(
            np.where(
                p == 0.5,
                0.5,
                pred == y
            ).mean()
        ),
        "macro_f1": float(
            f1_score(
                y,
                pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y, p)
        ),
        "ties": int(
            (p == 0.5).sum()
        )
    }


def train(root, seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)

    torch.set_num_threads(4)

    assert torch.cuda.is_available()

    device = torch.device("cuda:0")

    cache = root / "cache"

    info = load(
        cache / "summary.json"
    )

    for name, expected in (
        info["file_hashes"].items()
    ):

        assert file_sha(
            cache / name
        ) == expected

    checkpoint = load(
        cache / "checkpoint.json"
    )

    model_path = Path(
        checkpoint["snapshot"]
    )

    for name, expected in (
        checkpoint["file_hashes"].items()
    ):

        assert file_sha(
            model_path / name
        ) == expected

    records = [
        json.loads(line)
        for line in (
            cache / "pairs.jsonl"
        ).read_text().splitlines()
    ]

    ids = np.load(
        cache / "input_ids.npy",
        mmap_mode="r"
    )

    lengths = np.load(
        cache / "lengths.npy"
    )

    labels = np.load(
        cache / "labels.npy"
    )

    train_pairs = np.asarray([
        i for i, r in enumerate(records)
        if r["role"] == "train"
    ])

    val_pairs = np.asarray([
        i for i, r in enumerate(records)
        if r["role"] == "validation"
    ])

    assert len(train_pairs) == 24895

    assert len(val_pairs) == 6250

    def expand(pairs):

        return np.column_stack(
            [2*pairs, 2*pairs+1]
        ).reshape(-1)

    train_ids = expand(train_pairs)

    val_ids = expand(val_pairs)

    assert len(train_ids) == 49790

    assert len(val_ids) == 12500

    gold = np.asarray([
        records[i]["label"]
        for i in val_pairs
    ])

    assert np.array_equal(
        gold, labels[val_ids][1::2]
    )

    out = (
        root / "models"
        / f"seed_{seed}"
    )

    out.mkdir(
        parents=True,
        exist_ok=False
    )

    model = CodeRankerBinary(
        str(model_path)
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    assert all(
        p.requires_grad
        for p in model.encoder.parameters()
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WD
    )

    effective = BATCH * ACCUMULATION

    steps_per_epoch = math.ceil(
        len(train_ids)/effective
    )

    total_steps = (
        steps_per_epoch * EPOCHS
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            0.1 * total_steps
        ),
        num_training_steps=total_steps
    )

    rng = np.random.default_rng(seed)

    def batch(selected):

        width = int(
            lengths[selected].max()
        )

        x = np.asarray(
            ids[selected, :width],
            dtype=np.int64
        )

        mask = (
            np.arange(width)[None, :]
            < lengths[selected, None]
        )

        y = labels[selected]

        return (
            torch.from_numpy(x).to(device),
            torch.from_numpy(mask).to(device),
            torch.from_numpy(y).to(device)
        )

    @torch.no_grad()
    def evaluate():

        model.eval()

        margins = []

        for start in range(
            0, len(val_ids), BATCH
        ):

            selected = val_ids[
                start:start+BATCH
            ]

            x, mask, y = batch(selected)

            logits = model(x, mask)

            assert torch.isfinite(
                logits
            ).all()

            margins.extend(
                (
                    logits[:, 1]
                    - logits[:, 0]
                ).cpu().tolist()
            )

        margins = np.asarray(
            margins, dtype=np.float64
        )

        paired = margins.reshape(-1, 2)

        # Ranking by per-program correctness:
        # prefer the larger class-1 logit margin.

        delta = (
            paired[:, 1]
            - paired[:, 0]
        )

        probability = 1.0 / (
            1.0 + np.exp(
                -np.clip(delta, -60, 60)
            )
        )

        return probability, paired

    best = -1.0
    best_epoch = None

    history = []

    best_path = out / "best_model.pt"

    print(
        f"CodeRanker-Binary seed={seed} "
        f"parameters={parameters}",
        flush=True
    )

    for epoch in range(1, EPOCHS+1):

        model.train()

        order = rng.permutation(
            train_ids
        )

        loss_sum = 0.0

        optimizer_steps = 0

        for start in range(
            0, len(order), effective
        ):

            group = order[
                start:start+effective
            ]

            optimizer.zero_grad(
                set_to_none=True
            )

            for micro in range(
                0, len(group), BATCH
            ):

                selected = group[
                    micro:micro+BATCH
                ]

                x, mask, y = batch(
                    selected
                )

                logits = model(x, mask)

                loss = F.cross_entropy(
                    logits,
                    y,
                    reduction="sum"
                )

                assert torch.isfinite(loss)

                (
                    loss / len(group)
                ).backward()

                loss_sum += float(
                    loss.detach().item()
                )

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            scheduler.step()

            optimizer_steps += 1

            if optimizer_steps % 100 == 0:

                print(
                    f"Seed={seed} "
                    f"Epoch={epoch} "
                    f"Step={optimizer_steps}/"
                    f"{steps_per_epoch}",
                    flush=True
                )

        assert optimizer_steps == steps_per_epoch

        p, margins = evaluate()

        metrics = pair_metrics(gold, p)

        row = {
            "epoch": epoch,
            "train_loss":
                loss_sum / len(train_ids),
            "validation": metrics,
            "optimizer_steps": optimizer_steps
        }

        history.append(row)

        save(
            out / "history.json",
            history
        )

        print(
            f"Seed={seed} Epoch={epoch} "
            f"Loss={row['train_loss']:.6f} "
            f"ValF1={metrics['macro_f1']:.6f} "
            f"AUC={metrics['roc_auc']:.6f}",
            flush=True
        )

        if metrics["macro_f1"] > best:

            best = metrics["macro_f1"]

            best_epoch = epoch

            torch.save(
                model.state_dict(),
                best_path
            )

    assert best_epoch is not None

    model.load_state_dict(
        torch.load(
            best_path,
            map_location=device,
            weights_only=True
        )
    )

    p, margins = evaluate()

    metrics = pair_metrics(gold, p)

    assert abs(
        metrics["macro_f1"] - best
    ) < 1e-5

    assert np.array_equal(
        p > 0.5,
        margins[:, 1] > margins[:, 0]
    )

    prediction_path = (
        out / "validation_predictions.jsonl"
    )

    with prediction_path.open("w") as f:

        for j, i in enumerate(val_pairs):

            r = records[i]

            row = {
                k: r[k]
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
                "left_correctness_logit":
                    float(margins[j, 0]),
                "right_correctness_logit":
                    float(margins[j, 1]),
                "probability_right_accepted":
                    float(p[j]),
                "prediction":
                    int(p[j] > 0.5)
            })

            f.write(
                json.dumps(row) + "\n"
            )

    languages = np.asarray([
        records[i]["language"]
        for i in val_pairs
    ])

    by_language = {}

    for language in sorted(
        set(languages)
    ):

        mask = languages == language

        by_language[language] = (
            pair_metrics(
                gold[mask], p[mask]
            )
        )

    report = {
        "model": "CodeRanker-Binary-adapted",
        "reference": "Inala et al., NeurIPS 2022",
        "pretrained_encoder": MODEL,
        "model_revision": checkpoint["revision"],
        "seed": seed,
        "parameters": parameters,
        "encoder_fully_finetuned": True,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "training_contexts": len(train_ids),
        "validation_contexts": len(val_ids),
        "validation_pairs": len(val_pairs),
        "validation": metrics,
        "by_language": by_language,
        "checkpoint_sha256": file_sha(best_path),
        "prediction_sha256": file_sha(prediction_path),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "hyperparameters": {
            "learning_rate": LR,
            "weight_decay": WD,
            "epochs": EPOCHS,
            "microbatch": BATCH,
            "gradient_accumulation": ACCUMULATION,
            "maximum_sequence_length": MAX_LENGTH
        },
        "pair_score_is_calibrated_probability": False,
        "exact_original_reproduction": False,
        "test_evaluated": False
    }

    save(
        out / "summary.json",
        report
    )

    print(json.dumps(report, indent=2))

    print(
        f"[PASS] CodeRanker-Binary seed={seed} completed"
    )


def compare(root):

    runs = []

    for seed in SEEDS:

        directory = (
            root / "models"
            / f"seed_{seed}"
        )

        report = load(
            directory / "summary.json"
        )

        assert report["seed"] == seed

        assert not report["test_evaluated"]

        assert report["prediction_sha256"] == (
            file_sha(
                directory
                / "validation_predictions.jsonl"
            )
        )

        runs.append(report)

    assert len({
        r["model_revision"]
        for r in runs
    }) == 1

    results = {}

    print("\n===== CODERANKER-BINARY RESULTS =====")

    for name in (
        "accuracy",
        "tie_neutral_accuracy",
        "macro_f1",
        "roc_auc"
    ):

        x = np.asarray([
            r["validation"][name]
            for r in runs
        ])

        results[name] = {
            "mean": float(x.mean()),
            "sample_sd": float(x.std(ddof=1)),
            "values": x.tolist()
        }

        print(
            f"{name:24s} "
            f"{x.mean():.6f} +/- "
            f"{x.std(ddof=1):.6f}"
        )

    print("\n===== RESULTS BY SEED =====")

    for r in runs:

        print(
            r["seed"],
            r["validation"]
        )

    print("\n===== RESULTS BY LANGUAGE =====")

    languages = sorted(
        runs[0]["by_language"]
    )

    for language in languages:

        x = [
            r["by_language"][language]["macro_f1"]
            for r in runs
        ]

        print(
            language,
            "macro-F1:",
            round(float(np.mean(x)), 6),
            "seeds:", x
        )

    save(
        root / "comparison.json",
        {
            "model": "CodeRanker-Binary-adapted",
            "seeds": SEEDS,
            "completed_runs": len(runs),
            "metrics": results,
            "individual_runs": runs,
            "development_pilot": True,
            "exact_original_reproduction": False,
            "test_evaluated": False
        }
    )

    print("[PASS] Independent ranking baseline evaluated")
    print("[PASS] Both development runs reconciled")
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
            int(sys.argv[3])
        )

    elif action == "compare":

        compare(root)

    else:

        raise ValueError(action)

