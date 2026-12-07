"""Reconcile calibration outcomes against private references."""
import os as _pairwise_os

import base64
import hashlib
import json
import sys

from collections import Counter, defaultdict
from pathlib import Path

import natural_split_pilot as natural


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

CAL = AUDIT / "execution_calibration_20261206_001558"

RUN = AUDIT / "behavioural_calibration_retry_20261206_014719"


def load(path):

    return json.loads(path.read_text())


def sha(path):

    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(value):

    return base64.b64decode(value, validate=True)


summary = load(CAL / "summary.json")

reference_path = CAL / "private_reference/references.json"

assert sha(reference_path) == (
    summary["private_reference_sha256"]
)

assert sha(CAL / "worker_bundle.tar.gz") == (
    summary["worker_bundle_sha256"]
)

references = load(reference_path)

records = [
    json.loads(line)
    for line in (RUN / "results.jsonl")
    .read_text().splitlines()
]

assert records[0]["type"] == "start"

assert records[0]["physical_network_interfaces"] == []

assert records[-1]["type"] == "finished"

assert records[-1]["completed"] == 120

result_rows = [
    r for r in records
    if r["type"] == "result"
]

assert len(result_rows) == 120

results = {
    r["program_id"]: r
    for r in result_rows
}

assert len(results) == 120

assert set(results) == {
    p["program_id"]
    for r in references
    for p in r["programs"]
}

population = {
    r["pair_id"]: r
    for r in natural.load_all()[1]
}

status_counts = defaultdict(Counter)

verdict_outcomes = defaultdict(Counter)

pair_counts = defaultdict(Counter)

exact_counts = Counter()

errors = []

pair_rows = []

label_mapping = Counter()


def classify(a, b, accepted_side):

    if a is None or b is None:
        return "incomplete"

    if a and b:
        return "both_match"

    if not a and not b:
        return "neither_matches"

    preferred = "left" if a else "right"

    if preferred == accepted_side:
        return "agreement"

    return "contradiction"


for ref in references:

    language = ref["language"]

    pair = population[ref["original_pair_id"]]

    assert pair["fold_roles"][0] == "train"

    assert pair["problem_id"] == ref["problem_id"]

    assert pair["language"] == language

    assert pair["label"] == ref["label"]

    accepted_id = pair["accepted_id"]

    accepted_side = next(
        side for side in ("left", "right")
        if pair[side + "_id"] == accepted_id
    )

    label_mapping[
        f"label={pair['label']},accepted={accepted_side}"
    ] += 1

    expected_path = (
        CAL / "private_reference"
        / ref["expected_output_file"]
    )

    assert sha(expected_path) == (
        ref["expected_output_sha256"]
    )

    expected = expected_path.read_bytes()

    outcomes = {}

    for item in ref["programs"]:

        side = item["side"]

        assert item["submission_id"] == (
            pair[side + "_id"]
        )

        verdict = (
            "accepted"
            if side == accepted_side
            else "wrong_answer"
        )

        r = results[item["program_id"]]

        assert r["language"] == language

        status = r["status"]

        status_counts[language][status] += 1

        outcome = {
            "program_id": item["program_id"],
            "verdict": verdict,
            "status": status,
            "exact_match": None,
            "token_match": None
        }

        if status == "executed":

            e = r["execution"]

            assert e["exit_code"] == 0

            assert e["termination"] == "completed"

            observed = decode(e["stdout_base64"])

            assert len(observed) <= 65536

            outcome["exact_match"] = (
                observed == expected
            )

            outcome["token_match"] = (
                observed.split() == expected.split()
            )

            verdict_outcomes[verdict][
                "token_match"
                if outcome["token_match"]
                else "token_mismatch"
            ] += 1

        else:

            verdict_outcomes[verdict][status] += 1

            diagnostic = (
                r.get("execution")
                or r.get("compile")
                or {}
            )

            stderr = decode(
                diagnostic.get("stderr_base64", "")
            )

            error = {
                "program_id": item["program_id"],
                "problem_id": ref["problem_id"],
                "language": language,
                "verdict": verdict,
                "status": status,
                "exit_code": diagnostic.get("exit_code"),
                "stderr_preview": stderr[:2000].decode(
                    "utf-8", errors="replace"
                )
            }

            errors.append(error)

        outcomes[side] = outcome

    a = outcomes["left"]
    b = outcomes["right"]

    token_result = classify(
        a["token_match"],
        b["token_match"],
        accepted_side
    )

    exact_result = classify(
        a["exact_match"],
        b["exact_match"],
        accepted_side
    )

    pair_counts[language][token_result] += 1

    exact_counts[exact_result] += 1

    pair_rows.append({
        "pair_id": ref["original_pair_id"],
        "problem_id": ref["problem_id"],
        "component_id": ref["component_id"],
        "language": language,
        "accepted_side": accepted_side,
        "outcomes": outcomes,
        "token_comparison": token_result,
        "exact_comparison": exact_result
    })


assert len(pair_rows) == 60

total = Counter()

for counts in pair_counts.values():

    assert sum(counts.values()) == 10

    total.update(counts)

assert sum(total.values()) == 60

resolved = total["agreement"] + total["contradiction"]

metrics = {
    "pairs": 60,
    "programs": 120,
    "both_programs_executed": 60 - total["incomplete"],
    "candidate_discriminating_pairs": resolved,
    "candidate_agreements": total["agreement"],
    "candidate_contradictions": total["contradiction"],
    "candidate_discrimination_rate": resolved / 60,
    "conditional_verdict_agreement": (
        total["agreement"] / resolved
        if resolved else None
    ),
    "correct_candidate_resolution_rate":
        total["agreement"] / 60
}

print("\n===== PROGRAM EXECUTION BY LANGUAGE =====")

for language, counts in sorted(status_counts.items()):

    assert sum(counts.values()) == 20

    print(language, dict(counts))


print("\n===== EXECUTION BY ORIGINAL VERDICT =====")

for verdict, counts in verdict_outcomes.items():

    assert sum(counts.values()) == 60

    print(verdict, dict(counts))


print("\n===== RUNTIME ERROR DIAGNOSTICS =====")

for error in errors:

    print(json.dumps(error, ensure_ascii=True))


print("\n===== PAIR OUTCOMES BY LANGUAGE =====")

for language, counts in sorted(pair_counts.items()):

    print(language, dict(counts))


print("\n===== EXACT OUTPUT COMPARISON =====")

print(json.dumps(dict(exact_counts), indent=2))


print("\n===== WHITESPACE-TOKEN COMPARISON =====")

print(json.dumps(dict(total), indent=2))


print("\n===== PRELIMINARY BEHAVIOURAL METRICS =====")

print(json.dumps(metrics, indent=2))


print("\n===== LABEL ORIENTATION =====")

print(dict(label_mapping))


report = {
    "metrics": metrics,
    "status_by_language": {
        k: dict(v) for k, v in status_counts.items()
    },
    "outcomes_by_verdict": {
        k: dict(v) for k, v in verdict_outcomes.items()
    },
    "pair_outcomes_by_language": {
        k: dict(v) for k, v in pair_counts.items()
    },
    "exact_comparison": dict(exact_counts),
    "token_comparison": dict(total),
    "runtime_errors": errors,
    "label_orientation": dict(label_mapping),
    "pair_results": pair_rows,
    "results_sha256": sha(RUN / "results.jsonl"),
    "reference_sha256": sha(reference_path),
    "training_partition_only": True,
    "sample_semantics_reviewed": False,
    "final_behavioural_scoring": False,
    "validation_used": False,
    "test_evaluated": False
}

output = RUN / "comparison.json"

output.write_text(
    json.dumps(report, indent=2) + "\n"
)

print("\n[PASS] All 120 program records reconciled")
print("[PASS] All 60 pair identities verified")
print("[PASS] Original verdict orientation verified")
print("[PASS] No additional dataset execution")
print("[PASS] No held-out evaluation")
print("[REVIEW] Sample comparison remains provisional")
print("Output:", output)

