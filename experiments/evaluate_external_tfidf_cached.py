"""CPU-only TF-IDF transfer and language-matched evaluation."""

import hashlib
import json
import sys

from pathlib import Path
from collections import Counter

import numpy as np
import scipy.sparse as sp

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

import natural_split_pilot as natural
import controlled_leakage_pilot as base
import prepare_execution_calibration as prep

ROOT = Path(sys.argv[1])
AUDIT = ROOT.parent

EXT = AUDIT / "external_matched_repair_20261207_124428"

DIR = AUDIT / "directional_similarity_pilot_20261206_222504"

LANGUAGES = [
    "c++", "cpp", "java",
    "javascript", "python"
]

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

    with path.open() as f:

        return [
            json.loads(line)
            for line in f
        ]


def numpy_json(value):

    if isinstance(value,np.generic):
        return value.item()

    if isinstance(value,np.ndarray):
        return value.tolist()

    raise TypeError(
        f"Unsupported JSON type: {type(value).__name__}"
    )


def save(path,value):

    path.write_text(
        json.dumps(
            value, indent=2,
            sort_keys=True,
            allow_nan=False,
            default=numpy_json
        )+"\n"
    )


def write_rows(path,records):

    with path.open("w") as f:

        for r in records:

            f.write(json.dumps(
                r,ensure_ascii=False,
                allow_nan=False
            )+"\n")


def verify_ledger(directory):

    ledger = (
        directory/"result_checksums.txt"
    )

    verified = {}

    for line in ledger.read_text().splitlines():

        expected,name = line.split(maxsplit=1)

        path = Path(name)

        if not path.is_absolute():

            candidate = directory/path

            path = (
                candidate
                if candidate.is_file()
                else path
            )

        if not path.is_file():

            # Only source scripts may have moved.
            # Every result artifact must remain.

            assert path.suffix == ".py", path

            continue

        assert file_sha(path) == expected, path

        verified[str(path.resolve())] = expected

    return verified


print("===== VERIFY PREVIOUS EXPERIMENT ARTIFACTS =====")

external_verified = verify_ledger(EXT)

directional_verified = verify_ledger(DIR)

directional_summary_path = DIR/"summary.json"

assert str(
    directional_summary_path.resolve()
) in directional_verified, (
    "Original Phase 11M summary is not checksum-verified"
)

directional_summary = load(
    directional_summary_path
)

prediction_reconciliation = {}

print("[PASS] Original Phase 11M summary checksum verified")

external = rows(
    EXT/"external_inputs.jsonl"
)

external_ref = rows(
    EXT/"external_reference.jsonl"
)

protocol = load(
    EXT/"external_protocol.json"
)

assert file_sha(
    EXT/"external_inputs.jsonl"
) == protocol["inputs_sha256"]

assert file_sha(
    EXT/"external_reference.jsonl"
) == protocol["reference_sha256"]

assert len(external) == 656
assert len(external_ref) == 656

for x,r in zip(external,external_ref):

    assert x["pair_id"] == r["pair_id"]

    for side in ("left","right"):

        assert sha(
            x[side].encode()
        ) == r[side+"_sha256"]

assert len({
    r["component_id"] for r in external
}) == 164

print("[PASS] HumanEvalFix population verified")

print("===== LOAD CODENET DEVELOPMENT POPULATION =====")

population = natural.load_all()[1]

train = [
    r for r in population
    if r["fold_roles"][0] == "train"
]

val = [
    r for r in population
    if r["fold_roles"][0] == "validation"
]

assert len(train) == 24895
assert len(val) == 6250

sources,roles = base.load_source_inventory()

documents = {}

train_hashes = set()
val_hashes = set()


def source_text(r,side,expected_role):

    h = r[side+"_sha256"]

    assert roles[h] == expected_role

    if h not in documents:

        raw,_ = prep.source_bytes(
            r,side,sources
        )

        text = raw.decode(
            "utf-8",errors="strict"
        ).strip()

        assert sha(text.encode()) == h

        documents[h] = text

    return h


for role,records,inventory in (
    ("train",train,train_hashes),
    ("validation",val,val_hashes)
):

    for i,r in enumerate(records,1):

        for side in ("left","right"):

            inventory.add(
                source_text(r,side,role)
            )

        assert int(
            r["right_id"] == r["accepted_id"]
        ) == r["label"]

        if i % 5000 == 0:

            print(
                role,i,len(records),
                flush=True
            )

assert len(train_hashes) == 49767
assert len(val_hashes) == 12496
assert not train_hashes & val_hashes

print("[PASS] Training and validation sources separated")


print("===== RESTORE SAVED TF-IDF PARAMETERS =====")

from types import SimpleNamespace

cached_path = (
    ROOT/"tfidf_reconstructed_scores.npz"
)

cached_sha256 = file_sha(cached_path)

with np.load(
    cached_path,
    allow_pickle=False
) as cached:

    val_scores = cached["validation_scores"].copy()
    ext_scores = cached["external_scores"].copy()

    idf = cached["idf"].copy()

    coefficients = cached["coefficients"].copy()
    intercept = cached["intercept"].copy()
    classes = cached["classes"].copy()

    assert cached[
        "validation_pair_ids"
    ].tolist() == [
        r["pair_id"] for r in val
    ]

    assert cached[
        "external_pair_ids"
    ].tolist() == [
        r["pair_id"] for r in external_ref
    ]

assert val_scores.shape == (6250,)
assert ext_scores.shape == (656,)
assert coefficients.shape == (1,100000)
assert idf.shape == (100000,)
assert classes.tolist() == [0,1]

assert np.isfinite(val_scores).all()
assert np.isfinite(ext_scores).all()

assert np.isfinite(coefficients).all()
assert np.isfinite(idf).all()
assert np.isfinite(intercept).all()

assert np.all(intercept == 0)

model = SimpleNamespace(
    coef_=coefficients,
    intercept_=intercept,
    classes_=classes
)

train_keys = sorted(train_hashes)

configuration = {
    "token_pattern":r"\w+|[^\w\s]",
    "lowercase":False,
    "ngram_range":(1,2),
    "min_df":3,
    "max_features":100000,
    "sublinear_tf":True,
    "norm":"l2",
    "dtype":np.float32
}

vocab_path = (
    ROOT/"tfidf_reconstructed_vocabulary.json"
)

if vocab_path.is_file():

    vocabulary = load(vocab_path)

    assert len(vocabulary) == 100000

    vectorizer = TfidfVectorizer(
        **configuration,
        vocabulary=vocabulary
    )

    vectorizer.idf_ = idf.copy()

    print("[PASS] Existing vocabulary restored")

else:

    print(
        "===== RECONSTRUCT TRAINING-ONLY VOCABULARY ====="
    )

    vectorizer = TfidfVectorizer(
        **configuration
    )

    vectorizer.fit(
        [documents[h] for h in train_keys]
    )

    assert len(
        vectorizer.vocabulary_
    ) == 100000

    assert np.array_equal(
        vectorizer.idf_,idf
    ), "Reconstructed IDF differs from saved IDF"

    vocabulary = {
        token:int(index)
        for token,index in
        vectorizer.vocabulary_.items()
    }

    assert set(vocabulary.values()) == set(
        range(100000)
    )

    save(vocab_path,vocabulary)

    print("[PASS] Vocabulary reconstructed")
    print("[PASS] Original IDF reproduced exactly")

assert len(vectorizer.vocabulary_) == 100000

assert np.array_equal(
    vectorizer.idf_,idf
)

print("===== REPLAY SAVED PREDICTIONS =====")

val_keys = sorted(val_hashes)

X_val_docs = vectorizer.transform(
    [documents[h] for h in val_keys]
)

lookup = {
    h:i for i,h in enumerate(val_keys)
}

left = [
    lookup[r["left_sha256"]]
    for r in val
]

right = [
    lookup[r["right_sha256"]]
    for r in val
]

X_val = (
    X_val_docs[right]
    - X_val_docs[left]
)

X_ext = vectorizer.transform([
    r[side]
    for r in external
    for side in ("left","right")
])

X_external = X_ext[1::2]-X_ext[0::2]

def replay(x):

    return np.asarray(
        x @ coefficients.T
        + intercept
    ).reshape(-1)

replayed_validation = replay(X_val)

replayed_external = replay(X_external)

assert np.allclose(
    replayed_validation,val_scores,
    rtol=1e-7,atol=1e-8
)

assert np.allclose(
    replayed_external,ext_scores,
    rtol=1e-7,atol=1e-8
)

assert np.array_equal(
    replayed_validation>0,
    val_scores>0
)

assert np.array_equal(
    replayed_external>0,
    ext_scores>0
)

assert file_sha(cached_path) == cached_sha256

save(
    ROOT/"tfidf_cache_recovery.json",
    {
        "cached_scores_sha256":cached_sha256,
        "vocabulary_sha256":file_sha(vocab_path),
        "validation_pairs":6250,
        "external_pairs":656,
        "features":100000,
        "idf_exactly_reproduced":True,
        "validation_predictions_reproduced":True,
        "external_predictions_reproduced":True,
        "validation_max_absolute_score_error":
            float(np.max(np.abs(
                replayed_validation-val_scores
            ))),
        "external_max_absolute_score_error":
            float(np.max(np.abs(
                replayed_external-ext_scores
            ))),
        "logistic_regression_refitted":False,
        "gpu_used":False
    }
)

print("[PASS] Validation scores reproduced")
print("[PASS] External scores reproduced")
print("[PASS] No logistic regression retraining")
print("[PASS] NumPy vocabulary indices converted safely")

Y_val = np.asarray([
    r["label"] for r in val
])

Y_ext = np.asarray([
    r["label"] for r in external_ref
])

L_val = np.asarray([
    r["language"] for r in val
])

L_ext = np.asarray([
    r["language"] for r in external_ref
])

shared = sorted(set(L_ext))

assert set(shared) == {
    "cpp","java","javascript","python"
}

common = np.isin(L_val,shared)

COMP_ext = np.asarray([
    r["component_id"] for r in external_ref
])


def metrics(y,s):

    prediction = (s>0).astype(int)

    return {
        "pairs":len(y),
        "accuracy":float(
            accuracy_score(y,prediction)
        ),
        "macro_f1":float(
            f1_score(
                y,prediction,
                labels=[0,1],
                average="macro",
                zero_division=0
            )
        ),
        "tie_neutral_accuracy":float(
            np.where(
                s==0,0.5,prediction==y
            ).mean()
        ),
        "roc_auc":(
            float(roc_auc_score(y,s))
            if len(np.unique(y))==2
            else None
        ),
        "ties":int((s==0).sum())
    }


def macro_language_metrics(y,s,languages):

    report = {
        l:metrics(
            y[languages==l],
            s[languages==l]
        )
        for l in shared
    }

    return {
        "by_language":report,
        "equal_language_macro_f1":float(
            np.mean([
                r["macro_f1"]
                for r in report.values()
            ])
        ),
        "equal_language_tie_accuracy":float(
            np.mean([
                r["tie_neutral_accuracy"]
                for r in report.values()
            ])
        )
    }


methods = {
    "TFIDF-Supervised":{
        "validation":val_scores,
        "external":ext_scores
    }
}

print("===== ALIGN PREVIOUS EXTERNAL BASELINES =====")

previous = load(EXT/"summary.json")

val_ids = [
    r["pair_id"] for r in val
]

ext_ids = [
    r["pair_id"] for r in external_ref
]


def aligned_scores(path,references,offset):

    records = rows(path)

    lookup = {
        r["pair_id"]:r for r in records
    }

    assert len(records) == len(lookup)

    assert set(lookup) == {
        r["pair_id"] for r in references
    }

    result = []

    for ref in references:

        row = lookup[ref["pair_id"]]

        assert row["label"] == ref["label"]

        assert row["language"] == ref["language"]

        if "component_id" in row:

            assert row["component_id"] == (
                ref["component_id"]
            )

        if offset == .5 and "role" in row:

            assert row["role"] == "validation"

        s = float(
            row["right_preference_score"]
        ) - offset

        assert math_isfinite(s)

        assert row["prediction"] == int(s>0)

        result.append(s)

    return np.asarray(result)


def math_isfinite(x):
    return bool(np.isfinite(x))


for name in previous["methods"]:

    ep = EXT/"predictions"/f"{name}.jsonl"

    vp = DIR/"predictions"/f"{name}.jsonl"

    assert ep.is_file(),ep
    assert vp.is_file(),vp

    assert str(ep.resolve()) in external_verified

    historically_verified = (
        str(vp.resolve()) in directional_verified
    )

    v = aligned_scores(
        vp,val,offset=.5
    )

    # Reproduce the original saved metrics.
    # This is required even when a historical
    # prediction-file checksum is available.

    original_validation = (
        directional_summary["methods"][name]
        ["standalone"]
    )

    reproduced = metrics(Y_val,v)

    checked_metrics = {}

    for metric in (
        "macro_f1",
        "roc_auc",
        "accuracy",
        "tie_neutral_accuracy"
    ):

        if metric not in original_validation:
            continue

        expected = float(
            original_validation[metric]
        )

        observed = float(
            reproduced[metric]
        )

        assert abs(expected-observed) < 1e-8, (
            name,metric,expected,observed
        )

        checked_metrics[metric] = {
            "original":expected,
            "reproduced":observed
        }

    assert {
        "macro_f1","roc_auc"
    }.issubset(checked_metrics), (
        name,
        "Required historical metrics unavailable",
        list(original_validation)
    )

    if "ties" in original_validation:

        assert int(
            original_validation["ties"]
        ) == reproduced["ties"]

    prediction_reconciliation[name] = {
        "path":str(vp.resolve()),
        "pairs":len(v),
        "historical_checksum_available":
            historically_verified,
        "current_sha256":file_sha(vp),
        "original_summary_sha256":
            file_sha(directional_summary_path),
        "metrics_reproduced":checked_metrics,
        "historical_byte_integrity_established":
            historically_verified,
        "pair_alignment_verified":True,
        "verification_method":(
            "historical_checksum_and_metric_reproduction"
            if historically_verified
            else "pair_alignment_and_metric_reproduction"
        )
    }

    print(
        "[PASS]",name,
        "Historical metrics reproduced;",
        "original checksum available"
        if historically_verified
        else "supplemental fingerprint recorded"
    )

    e = aligned_scores(
        ep,external_ref,offset=0.
    )

    original = previous["methods"][name]

    assert abs(
        metrics(Y_ext,e)["macro_f1"]
        - original["macro_f1"]
    ) < 1e-10

    methods[name] = {
        "validation":v,
        "external":e
    }

assert len(methods)==15

assert len(prediction_reconciliation) == 14

save(
    ROOT/"prediction_reconciliation.json",
    prediction_reconciliation
)

print("[PASS] All fourteen previous methods aligned")

print(
    "Historical prediction checksums available:",
    sum(
        r["historical_checksum_available"]
        for r in prediction_reconciliation.values()
    ),
    "/14"
)

print(
    "[PASS] All original F1 and AUC values reproduced"
)

print(
    "[PASS] Supplemental prediction fingerprints saved"
)

print("===== BUILD TASK-CLUSTER BOOTSTRAP =====")

components,inverse = np.unique(
    COMP_ext,return_inverse=True
)

assert len(components)==164

sizes = np.bincount(inverse)

rng = np.random.default_rng(SEED)

draw = rng.integers(
    0,len(components),
    size=(2000,len(components))
)

denom = sizes[draw].sum(axis=1)


def correct(y,s):

    return np.where(
        s==0,.5,(s>0)==y
    ).astype(float)


def bootstrap_ci(values):

    totals = np.bincount(
        inverse,weights=values
    )

    boot = totals[draw].sum(axis=1)/denom

    return {
        "estimate":float(values.mean()),
        "ci95":np.quantile(
            boot,[.025,.975]
        ).tolist(),
        "task_families":164,
        "replicates":2000
    }


print("\n===== LANGUAGE-MATCHED TRANSFER RESULTS =====")

print("Shared validation pairs:",int(common.sum()))

print("Language counts:",dict(
    Counter(L_val[common])
))

print(
    f"{'Method':22s}"
    f"{'ID F1':>9s}"
    f"{'OOD F1':>9s}"
    f"{'Delta':>9s}"
    f"{'OOD AUC':>10s}"
)

report = {}

for name,scores in methods.items():

    v = scores["validation"]
    e = scores["external"]

    id_metrics = metrics(
        Y_val[common],
        v[common]
    )

    ood_metrics = metrics(
        Y_ext,e
    )

    id_language = macro_language_metrics(
        Y_val[common],
        v[common],
        L_val[common]
    )

    ood_language = macro_language_metrics(
        Y_ext,e,L_ext
    )

    delta = (
        ood_metrics["macro_f1"]
        - id_metrics["macro_f1"]
    )

    report[name] = {
        "all_validation_languages":
            metrics(Y_val,v),
        "shared_language_validation":
            id_metrics,
        "external":ood_metrics,
        "validation_equal_language":
            id_language,
        "external_equal_language":
            ood_language,
        "external_minus_validation_f1":
            float(delta),
        "external_minus_equal_language_f1":
            (
                ood_language[
                    "equal_language_macro_f1"
                ]
                - id_language[
                    "equal_language_macro_f1"
                ]
            ),
        "external_accuracy_task_bootstrap":
            bootstrap_ci(correct(Y_ext,e)),
        "external_accuracy_minus_random":
            bootstrap_ci(correct(Y_ext,e)-.5)
    }

    print(
        f"{name:22s}"
        f"{id_metrics['macro_f1']:9.4f}"
        f"{ood_metrics['macro_f1']:9.4f}"
        f"{delta:9.4f}"
        f"{ood_metrics['roc_auc']:10.4f}"
    )

print("\n===== SEED-AVERAGED MATCHED RESULTS =====")

groups = {}

for prefix in (
    "S-Frozen","S-Learned","CodeRanker"
):

    names = [
        n for n in report
        if n.startswith(prefix+"-")
    ]

    groups[prefix] = {}

    for condition in (
        "shared_language_validation",
        "external"
    ):

        values = np.asarray([
            report[n][condition]["macro_f1"]
            for n in names
        ])

        groups[prefix][condition] = {
            "mean":float(values.mean()),
            "sample_sd":float(values.std(ddof=1)),
            "seeds":len(values)
        }

    print(prefix,json.dumps(groups[prefix]))

print("\n===== SUPERVISED TF-IDF RESULTS =====")

print(json.dumps(
    report["TFIDF-Supervised"],
    indent=2
))

# Preserve coefficients and vocabulary
# independently of Python pickle.

save(
    ROOT/"tfidf_vocabulary.json",
    vectorizer.vocabulary_
)

np.savez_compressed(
    ROOT/"tfidf_parameters.npz",
    idf=vectorizer.idf_,
    coefficients=model.coef_,
    intercept=model.intercept_,
    classes=model.classes_
)

for role,records,scores in (
    ("validation",val,val_scores),
    ("external",external_ref,ext_scores)
):

    write_rows(
        ROOT/"predictions"/f"{role}.jsonl",
        [
            {
                "pair_id":r["pair_id"],
                "language":r["language"],
                "component_id":r["component_id"],
                "label":r["label"],
                "right_preference_score":float(s),
                "prediction":int(s>0),
                "role":role
            }
            for r,s in zip(records,scores)
        ]
    )

save(
    ROOT/"summary.json",
    {
        "methods":report,
        "seed_averages":groups,
        "external_pairs":656,
        "external_task_families":164,
        "shared_validation_pairs":int(common.sum()),
        "shared_languages":shared,
        "training_pairs":len(train),
        "training_unique_programs":len(train_keys),
        "features":len(vectorizer.vocabulary_),
        "tfidf_training_seed":42,
        "tfidf_training_only":True,
        "new_training_runs":1,
        "logistic_regression_refitted_in_recovery":False,
        "cached_tfidf_predictions_replayed":True,
        "tfidf_cache_recovery":"tfidf_cache_recovery.json",
        "new_gpu_inferences":0,
        "external_tests_executed":False,
        "held_out_codenet_test_evaluated":False,
        "prediction_reconciliation":
            "prediction_reconciliation.json",
        "historical_prediction_checksums_available":
            sum(
                r["historical_checksum_available"]
                for r in prediction_reconciliation.values()
            ),
        "historical_metrics_reproduced":True,
        "bootstrap_multiple_comparison_adjusted":False,
        "cross_benchmark_differences_causal":False
    }
)

print("[PASS] Supervised TF-IDF transfer evaluated")
print("[PASS] Four-language comparisons completed")
print("[PASS] External task-cluster intervals computed")
print("[PASS] No GPU use")
print("[PASS] CodeNet held-out test untouched")

