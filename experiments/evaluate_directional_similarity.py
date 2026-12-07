"""Training-free directional similarity and hybrid extensions."""

import hashlib
import json
import math
import re
import sys

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from transformers import AutoModel, AutoTokenizer

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

import natural_split_pilot as natural
import controlled_leakage_pilot as base
import prepare_execution_calibration as prep

from train_coderanker_binary import (
    DescriptionParser,
    SPEC
)


OUT, RANKER, SCRATCH, HYBRID = map(
    Path, sys.argv[1:]
)

MAX_LENGTH = 512
BATCH = 16

TOKEN = re.compile(
    r"\w+|[^\w\s]",
    re.UNICODE
)

N = 6250
BOOTSTRAPS = 2000
SEED = 2026


def sha(data):

    return hashlib.sha256(data).hexdigest()


def file_sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):

            h.update(block)

    return h.hexdigest()


def load(path):

    return json.loads(path.read_text())


def rows(path):

    with path.open("rb") as f:

        for line in f:

            yield json.loads(line)


def save(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=2,
            sort_keys=True,
            allow_nan=False
        ) + "\n"
    )


def lexical(text):

    return TOKEN.findall(text)


def counter(text):

    return Counter(
        lexical(text.casefold())
    )


def cosine(a, b):

    if not a or not b:
        return 0.0

    dot = sum(
        n * b.get(t, 0)
        for t, n in a.items()
    )

    norm_a = math.sqrt(
        sum(n*n for n in a.values())
    )

    norm_b = math.sqrt(
        sum(n*n for n in b.values())
    )

    return dot / (norm_a * norm_b)


def jaccard(a, b):

    x = set(a)
    y = set(b)

    union = x | y

    return (
        len(x & y) / len(union)
        if union else 0.0
    )


def edit_distance(a, b):

    """Exact unit-cost Levenshtein distance.

    Myers bit-vector algorithm over lexical tokens.
    """

    if len(a) > len(b):

        a, b = b, a

    m = len(a)

    if m == 0:
        return len(b)

    masks = {}

    for i, token in enumerate(a):

        masks[token] = (
            masks.get(token, 0)
            | (1 << i)
        )

    full = (1 << m) - 1

    top = 1 << (m-1)

    pv = full
    mv = 0
    score = m

    for token in b:

        eq = masks.get(token, 0)

        xv = eq | mv

        xh = (
            (((eq & pv) + pv) ^ pv)
            | eq
        )

        ph = mv | ~(xh | pv)

        mh = pv & xh

        if ph & top:

            score += 1

        elif mh & top:

            score -= 1

        ph = (ph << 1) | 1

        mh <<= 1

        pv = (
            mh | ~(xv | ph)
        ) & full

        mv = (ph & xv) & full

    return score


def reference_edit(a, b):

    previous = list(
        range(len(b)+1)
    )

    for i, x in enumerate(a, 1):

        current = [i]

        for j, y in enumerate(b, 1):

            current.append(min(
                previous[j]+1,
                current[j-1]+1,
                previous[j-1]+int(x != y)
            ))

        previous = current

    return previous[-1]


def test_edit_distance():

    rng = np.random.default_rng(SEED)

    cases = [
        ([], []),
        ([], [1, 2]),
        ([1, 2], [1, 2]),
        ([1, 2], [2, 1]),
        ([1]*100, [2]*100)
    ]

    for _ in range(1000):

        a = rng.integers(
            0, 7,
            size=int(rng.integers(0, 25))
        ).tolist()

        b = rng.integers(
            0, 7,
            size=int(rng.integers(0, 25))
        ).tolist()

        cases.append((a, b))

    for a, b in cases:

        expected = reference_edit(a, b)

        assert edit_distance(a, b) == expected

        assert edit_distance(b, a) == expected

    print("[PASS] Exact edit-distance implementation verified")


test_edit_distance()

print("===== LOAD ALIGNED VALIDATION POPULATION =====")

population = natural.load_all()[1]

records = sorted(
    [
        r for r in population
        if r["fold_roles"][0] == "validation"
    ],
    key=lambda r: r["pair_id"]
)

assert len(records) == N

pair_ids = [
    r["pair_id"] for r in records
]

assert len(set(pair_ids)) == N

lookup = {
    r["pair_id"]: r for r in records
}

sources, roles = base.load_source_inventory()

Y = np.asarray([
    int(r["label"]) for r in records
])

LANG = np.asarray([
    r["language"] for r in records
])

COMP = np.asarray([
    r["component_id"] for r in records
])

assert set(Y.tolist()) == {0, 1}

for r in records:

    assert r["label"] == int(
        r["right_id"] == r["accepted_id"]
    )

    assert roles[r["left_sha256"]] == "validation"
    assert roles[r["right_sha256"]] == "validation"

print("[PASS] All 6250 validation pairs verified")

print("===== VERIFY EXISTING RANKER CACHE =====")

cache = RANKER / "cache"

rank_info = load(cache / "summary.json")

assert rank_info["test_evaluated"] is False

for name, expected in (
    rank_info["file_hashes"].items()
):

    assert file_sha(
        cache / name
    ) == expected

checkpoint = load(cache / "checkpoint.json")

model_path = Path(
    checkpoint["snapshot"]
)

assert checkpoint["repository"] == (
    "microsoft/codebert-base"
)

for name, expected in (
    checkpoint["file_hashes"].items()
):

    assert file_sha(
        model_path / name
    ) == expected

spec_inventory = load(
    cache / "specifications.json"
)

documents = {}

specifications = {}

for r in records:

    pid = r["problem_id"]

    if pid not in specifications:

        path = SPEC / f"{pid}.html"

        old = spec_inventory[pid]

        if path.is_file():

            raw = path.read_bytes()

            assert sha(raw) == (
                old["original_html_sha256"]
            )

            parser = DescriptionParser()

            parser.feed(
                raw.decode(
                    "utf-8",
                    errors="replace"
                )
            )

            parser.close()

            text = parser.text()

        else:

            assert old["original_html_sha256"] is None

            text = ""

        assert sha(text.encode()) == (
            old["description_text_sha256"]
        )

        specifications[pid] = text

    for side in ("left", "right"):

        h = r[side + "_sha256"]

        if h in documents:
            continue

        raw, _ = prep.source_bytes(
            r, side, sources
        )

        text = raw.decode(
            "utf-8", errors="strict"
        ).strip()

        assert sha(text.encode()) == h

        documents[h] = text

assert len(documents) == 12496

print("Unique validation programs:", len(documents))
print("Validation specifications:", len(specifications))
print("[PASS] Specification provenance verified")

print("===== TRAINING-FREE LEXICAL SIMILARITY =====")

code_counts = {
    h: counter(text)
    for h, text in documents.items()
}

spec_counts = {
    pid: counter(text)
    for pid, text in specifications.items()
}

lex_cos = []
lex_jaccard = []

edit_rows = []

for i, r in enumerate(records, 1):

    pid = r["problem_id"]

    a = r["left_sha256"]
    b = r["right_sha256"]

    s = spec_counts[pid]

    ca = code_counts[a]
    cb = code_counts[b]

    # Fixed scoring direction:
    # greater specification similarity is preferred.

    d1 = (
        cosine(cb, s)
        - cosine(ca, s)
    )

    d2 = (
        jaccard(cb, s)
        - jaccard(ca, s)
    )

    lex_cos.append(
        0.5 + 0.5*d1
    )

    lex_jaccard.append(
        0.5 + 0.5*d2
    )

    ta = lexical(documents[a])
    tb = lexical(documents[b])

    distance = edit_distance(ta, tb)

    denominator = max(
        len(ta), len(tb)
    )

    normalized = (
        distance / denominator
        if denominator else 0.0
    )

    assert 0 <= normalized <= 1

    edit_rows.append({
        "pair_id": r["pair_id"],
        "problem_id": pid,
        "component_id": r["component_id"],
        "language": r["language"],
        "left_tokens": len(ta),
        "right_tokens": len(tb),
        "token_edit_distance": distance,
        "normalized_edit_distance": normalized
    })

    if i % 1000 == 0:

        print(
            f"Lexical and edit-distance pairs: {i}/{N}",
            flush=True
        )

with (
    OUT / "edit_distances.jsonl"
).open("w") as f:

    for r in edit_rows:

        f.write(json.dumps(r) + "\n")

del code_counts, spec_counts

print("[PASS] Lexical similarity computed")
print("[PASS] Exact edit-distance denominators saved")

print("===== FROZEN CODEBERT ENCODING =====")

assert torch.cuda.is_available()

torch.set_num_threads(4)

device = torch.device("cuda:0")

tokenizer = AutoTokenizer.from_pretrained(
    str(model_path),
    local_files_only=True,
    trust_remote_code=False
)

model = AutoModel.from_pretrained(
    str(model_path),
    local_files_only=True,
    trust_remote_code=False
).to(device)

model.requires_grad_(False)

model.eval()

assert not any(
    p.requires_grad
    for p in model.parameters()
)

stats = {}


@torch.inference_mode()
def encode_all(mapping, name):

    keys = sorted(mapping)

    embeddings = {}

    truncated = 0
    empty = 0

    dimension = model.config.hidden_size

    limit = (
        MAX_LENGTH
        - tokenizer.num_special_tokens_to_add(
            pair=False
        )
    )

    for start in range(
        0, len(keys), BATCH
    ):

        selected = keys[
            start:start+BATCH
        ]

        raw = tokenizer(
            [mapping[k] for k in selected],
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False
        )["input_ids"]

        prepared = []

        for tokens in raw:

            truncated += int(
                len(tokens) > limit
            )

            empty += int(not tokens)

            content = tokens[:limit]

            ids = tokenizer.build_inputs_with_special_tokens(
                content
            )

            # CodeBERT uses RoBERTa single-sequence
            # formatting: <s> content </s>.

            assert ids == (
                [tokenizer.bos_token_id]
                + content
                + [tokenizer.eos_token_id]
            )

            special_mask = (
                [1] + [0] * len(content) + [1]
            )

            assert len(ids) == len(special_mask)
            assert len(ids) <= MAX_LENGTH

            item = {
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "special_tokens_mask": special_mask
            }

            prepared.append(item)

        batch = tokenizer.pad(
            prepared,
            padding=True,
            return_tensors="pt"
        )

        special = batch.pop(
            "special_tokens_mask"
        ).to(device)

        ids = batch["input_ids"].to(device)

        mask = batch["attention_mask"].to(device)

        hidden = model(
            input_ids=ids,
            attention_mask=mask,
            return_dict=True
        ).last_hidden_state

        content_mask = (
            mask.bool()
            & ~special.bool()
        ).unsqueeze(-1)

        weights = content_mask.to(
            hidden.dtype
        )

        pooled = (
            (hidden * weights).sum(dim=1)
            / weights.sum(dim=1).clamp_min(1)
        )

        pooled = torch.nn.functional.normalize(
            pooled,
            p=2,
            dim=1
        )

        array = pooled.cpu().numpy()

        assert array.shape == (
            len(selected), dimension
        )

        assert np.isfinite(array).all()

        for key, vector in zip(
            selected, array
        ):

            embeddings[key] = vector.copy()

        if (
            (start // BATCH) % 100 == 0
            or start+BATCH >= len(keys)
        ):

            print(
                f"{name}: "
                f"{min(start+BATCH,len(keys))}/{len(keys)}",
                flush=True
            )

    stats[name] = {
        "documents": len(keys),
        "truncated_documents": truncated,
        "empty_documents": empty
    }

    return embeddings


code_vectors = encode_all(
    documents, "programs"
)

spec_vectors = encode_all(
    specifications, "specifications"
)

np.savez_compressed(
    OUT / "frozen_codebert_vectors.npz",
    code_keys=np.asarray(
        sorted(code_vectors)
    ),
    code_vectors=np.stack([
        code_vectors[h]
        for h in sorted(code_vectors)
    ]),
    specification_keys=np.asarray(
        sorted(spec_vectors)
    ),
    specification_vectors=np.stack([
        spec_vectors[p]
        for p in sorted(spec_vectors)
    ])
)

contextual = []

max_swap_error = 0.0

for r in records:

    a = code_vectors[r["left_sha256"]]

    b = code_vectors[r["right_sha256"]]

    s = spec_vectors[r["problem_id"]]

    sa = float(np.dot(a, s))
    sb = float(np.dot(b, s))

    delta = sb - sa

    p = float(np.clip(
        0.5 + 0.25*delta,
        0, 1
    ))

    reverse = float(np.clip(
        0.5 + 0.25*(sa-sb),
        0, 1
    ))

    max_swap_error = max(
        max_swap_error,
        abs(p+reverse-1)
    )

    contextual.append(p)

assert max_swap_error < 1e-6

print("[PASS] Frozen contextual similarity computed")
print("[PASS] Contextual score antisymmetry verified")

del model

torch.cuda.empty_cache()

print("===== VERIFY SAVED BEHAVIOURAL PREDICTIONS =====")

execution_path = (
    HYBRID / "validation_execution_predictions.jsonl"
)

ledger = {}

for line in (
    HYBRID / "result_checksums.txt"
).read_text().splitlines():

    digest, name = line.split(maxsplit=1)

    ledger[Path(name).name] = digest

assert file_sha(execution_path) == (
    ledger[execution_path.name]
)

assert file_sha(
    HYBRID / "summary.json"
) == ledger["summary.json"]

hybrid_summary = load(
    HYBRID / "summary.json"
)

assert hybrid_summary["validation_pairs"] == N
assert hybrid_summary["test_evaluated"] is False

evidence = {}

for r in rows(execution_path):

    pid = r["pair_id"]

    assert pid not in evidence

    ref = lookup[pid]

    for field in (
        "problem_id",
        "component_id",
        "language"
    ):

        assert r[field] == ref[field]

    a = r["left_restricted_match"]
    b = r["right_restricted_match"]

    expected = (
        int(b)
        if a is not None
        and b is not None
        and a != b
        else None
    )

    assert expected == (
        r["restricted_prediction"]
    )

    evidence[pid] = (
        r["unrestricted_prediction"],
        r["restricted_prediction"]
    )

assert set(evidence) == set(pair_ids)

U = np.asarray([
    np.nan
    if evidence[p][0] is None
    else evidence[p][0]
    for p in pair_ids
], dtype=np.float64)

R = np.asarray([
    np.nan
    if evidence[p][1] is None
    else evidence[p][1]
    for p in pair_ids
], dtype=np.float64)

assert np.isfinite(U).sum() == 2060

assert np.isfinite(R).sum() == 1781

assert (
    R[np.isfinite(R)]
    == Y[np.isfinite(R)]
).sum() == 1766

print("[PASS] Original behavioural results reproduced")


def neutral_correct(y, p):

    return np.where(
        p == 0.5,
        0.5,
        (p > 0.5) == y
    ).astype(np.float64)


def metrics(y, p):

    pred = (p > 0.5).astype(int)

    return {
        "pairs": len(y),
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "tie_neutral_accuracy": float(
            neutral_correct(y,p).mean()
        ),
        "macro_f1": float(
            f1_score(
                y, pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )
        ),
        "roc_auc": (
            float(roc_auc_score(y,p))
            if len(np.unique(y)) == 2
            else None
        ),
        "ties": int(
            (p == 0.5).sum()
        ),
        "predicted_right": int(
            pred.sum()
        )
    }


components, inverse = np.unique(
    COMP,
    return_inverse=True
)

sizes = np.bincount(inverse)

rng = np.random.default_rng(SEED)

bootstrap_indices = rng.integers(
    0, len(components),
    size=(BOOTSTRAPS, len(components))
)

bootstrap_denominators = (
    sizes[bootstrap_indices].sum(axis=1)
)


def contrast(a, b):

    delta = (
        neutral_correct(Y,b)
        - neutral_correct(Y,a)
    )

    per_component = np.bincount(
        inverse,
        weights=delta,
        minlength=len(components)
    )

    values = (
        per_component[bootstrap_indices]
        .sum(axis=1)
        / bootstrap_denominators
    )

    return {
        "delta_tie_neutral_accuracy":
            float(delta.mean()),
        "ci95": np.quantile(
            values,[0.025,0.975]
        ).tolist(),
        "components": len(components),
        "bootstrap_replicates": BOOTSTRAPS,
        "conditional_on_existing_model": True
    }


def saved_predictions(path):

    report = load(
        path.parent / "summary.json"
    )

    assert report["test_evaluated"] is False

    assert file_sha(path) == (
        report["prediction_sha256"]
    )

    result = {}

    for r in rows(path):

        pid = r["pair_id"]

        assert pid not in result

        ref = lookup[pid]

        assert r["role"] == "validation"

        for field in (
            "problem_id",
            "component_id",
            "language",
            "label"
        ):

            assert r[field] == ref[field]

        value = float(
            r["probability_right_accepted"]
        )

        assert 0 <= value <= 1

        assert r["prediction"] == int(
            value > 0.5
        )

        result[pid] = value

    assert set(result) == set(pair_ids)

    return np.asarray([
        result[p] for p in pair_ids
    ])


methods = {
    "TF-LexCos": np.asarray(lex_cos),
    "TF-Jaccard": np.asarray(lex_jaccard),
    "TF-CodeBERT": np.asarray(contextual)
}

for seed in (42, 123):

    path = (
        RANKER / "models"
        / f"seed_{seed}"
        / "validation_predictions.jsonl"
    )

    methods[
        f"CodeRanker-{seed}"
    ] = saved_predictions(path)

for seed in (
    42,123,456,789,2026
):

    for mode in (
        "S-Frozen",
        "S-Learned"
    ):

        path = (
            SCRATCH / "models"
            / f"seed_{seed}"
            / mode
            / "validation_predictions.jsonl"
        )

        methods[
            f"{mode}-{seed}"
        ] = saved_predictions(path)

assert len(methods) == 15

print("[PASS] All twelve learned baseline runs aligned")

print("===== EVALUATE ALL METHODS =====")

reports = {}

for name, p in methods.items():

    p = np.clip(
        p.astype(np.float64),
        0, 1
    )

    assert p.shape == (N,)

    assert np.isfinite(p).all()

    hu = np.where(
        np.isfinite(U),U,p
    )

    hr = np.where(
        np.isfinite(R),R,p
    )

    result = {
        "standalone": metrics(Y,p),
        "hybrid_unrestricted": metrics(Y,hu),
        "hybrid_restricted": metrics(Y,hr),
        "restricted_contrast":
            contrast(p,hr),
        "by_language": {}
    }

    for lang in sorted(set(LANG)):

        mask = LANG == lang

        result["by_language"][lang] = {
            "standalone":
                metrics(Y[mask],p[mask]),
            "hybrid_restricted":
                metrics(Y[mask],hr[mask])
        }

    reports[name] = result

    with (
        OUT / "predictions"
        / f"{name}.jsonl"
    ).open("w") as f:

        for i,r in enumerate(records):

            f.write(json.dumps({
                "pair_id": r["pair_id"],
                "problem_id": r["problem_id"],
                "component_id": r["component_id"],
                "language": r["language"],
                "role": "validation",
                "label": int(Y[i]),
                "right_preference_score":
                    float(p[i]),
                "prediction":
                    int(p[i]>0.5),
                "hybrid_unrestricted_score":
                    float(hu[i]),
                "hybrid_restricted_score":
                    float(hr[i])
            })+"\n")

print("\n===== DIRECTIONAL AND HYBRID RESULTS =====")

print(
    f"{'Model':22s}"
    f"{'F1':>10s}"
    f"{'AUC':>10s}"
    f"{'Hybrid-U':>12s}"
    f"{'Hybrid-R':>12s}"
    f"{'Ties':>8s}"
)

for name,r in reports.items():

    print(
        f"{name:22s}"
        f"{r['standalone']['macro_f1']:10.4f}"
        f"{r['standalone']['roc_auc']:10.4f}"
        f"{r['hybrid_unrestricted']['macro_f1']:12.4f}"
        f"{r['hybrid_restricted']['macro_f1']:12.4f}"
        f"{r['standalone']['ties']:8d}"
    )

grouped = {}

for prefix in (
    "CodeRanker",
    "S-Frozen",
    "S-Learned"
):

    selected = [
        r for name,r in reports.items()
        if name.startswith(prefix+"-")
    ]

    grouped[prefix] = {}

    for configuration in (
        "standalone",
        "hybrid_unrestricted",
        "hybrid_restricted"
    ):

        grouped[prefix][configuration] = {}

        for metric in (
            "macro_f1",
            "roc_auc",
            "tie_neutral_accuracy"
        ):

            values = np.asarray([
                r[configuration][metric]
                for r in selected
            ])

            grouped[prefix][configuration][metric] = {
                "mean": float(values.mean()),
                "sample_sd": float(
                    values.std(ddof=1)
                ),
                "values": values.tolist()
            }

print("\n===== SEED-AVERAGED HYBRID RESULTS =====")

for name, group in grouped.items():

    print(
        name,
        "Standalone:",
        round(
            group["standalone"]["macro_f1"]["mean"],
            6
        ),
        "Restricted:",
        round(
            group["hybrid_restricted"]["macro_f1"]["mean"],
            6
        )
    )

print("\n===== EDIT-DISTANCE BIN COUNTS =====")

bounds = [
    0.01,0.05,0.10,0.20,0.50
]

names = [
    "[0,0.01)",
    "[0.01,0.05)",
    "[0.05,0.10)",
    "[0.10,0.20)",
    "[0.20,0.50)",
    "[0.50,1]"
]

distances = np.asarray([
    r["normalized_edit_distance"]
    for r in edit_rows
])

bins = np.searchsorted(
    bounds,distances,side="right"
)

edit_summary = {}

for i,name in enumerate(names):

    mask = bins == i

    n = int(mask.sum())

    edit_summary[name] = {
        "pairs": n,
        "fraction": n/N,
        "by_language": {
            lang: int(
                (mask & (LANG==lang)).sum()
            )
            for lang in sorted(set(LANG))
        }
    }

    if n:

        edit_summary[name]["models"] = {
            method: {
                "standalone":
                    metrics(Y[mask],p[mask]),
                "restricted_hybrid":
                    metrics(
                        Y[mask],
                        np.where(
                            np.isfinite(R[mask]),
                            R[mask],
                            p[mask]
                        )
                    )
            }
            for method,p in methods.items()
        }

    print(
        f"{name:16s} "
        f"{n:6d} "
        f"{100*n/N:7.2f}%"
    )

assert sum(
    r["pairs"]
    for r in edit_summary.values()
) == N

save(
    OUT / "edit_distance_summary.json",
    {
        "distance":
            "unit_cost_token_Levenshtein",
        "normalization":
            "maximum_candidate_token_length",
        "tokenization": TOKEN.pattern,
        "case_sensitive": True,
        "truncated_for_edit_distance": False,
        "bins": edit_summary,
        "validation_pairs": N
    }
)

report = {
    "validation_pairs": N,
    "training_free_methods": 3,
    "reused_learned_baseline_runs": 12,
    "total_method_runs": 15,
    "hybrid_configurations": 30,
    "methods": reports,
    "seed_averaged_results": grouped,
    "encoder": checkpoint["repository"],
    "encoder_revision": checkpoint["revision"],
    "encoder_finetuned": False,
    "maximum_encoder_tokens": MAX_LENGTH,
    "encoder_truncation": "prefix",
    "encoder_pooling":
        "mean_non_special_content_tokens",
    "encoding_statistics": stats,
    "antisymmetry_max_error": max_swap_error,
    "empty_specification_policy":
        "equal_scores",
    "hard_prediction_tie": "left",
    "tie_neutral_accuracy_reported": True,
    "scores_are_calibrated_probabilities": False,
    "edit_distance_bin_counts": {
        k:v["pairs"]
        for k,v in edit_summary.items()
    },
    "new_training_runs": 0,
    "new_program_executions": 0,
    "validation_scored": True,
    "test_evaluated": False,
    "development_pilot": True
}

save(OUT/"summary.json",report)

print("\n[PASS] All three training-free controls evaluated")
print("[PASS] Twelve learned baseline runs evaluated with execution")
print("[PASS] Exact edit-distance bins reconciled")
print("[PASS] No new model training")
print("[PASS] No additional program execution")
print("[PASS] No held-out test evaluation")
print("Output:",OUT)
