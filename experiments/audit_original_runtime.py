"""Recover original language versions from CodeNet metadata."""
import os as _pairwise_os

import csv
import hashlib
import json
import sys

from collections import Counter, defaultdict
from pathlib import Path

import natural_split_pilot as natural


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

METADATA = Path(
    (_pairwise_os.environ['CODENET_METADATA_ROOT'] + '/metadata')
)

CALIBRATION = (
    AUDIT / "execution_calibration_20261206_001558"
)

BEHAVIOUR = (
    AUDIT / "behavioural_calibration_retry_20261206_014719"
)

OUTPUT = Path(sys.argv[1])


def save(path, value):

    path.write_text(
        json.dumps(
            value, indent=2, sort_keys=True
        ) + "\n"
    )


def load(path):

    return json.loads(path.read_text())


print("===== LOAD DEVELOPMENT POPULATION =====")

population = natural.load_all()[1]

role_counts = Counter(
    r["fold_roles"][0] for r in population
)

print("Observed partition counts:", dict(role_counts))

validation_roles = [
    role for role in ("val", "validation")
    if role in role_counts
]

assert len(validation_roles) == 1, dict(role_counts)

validation_role = validation_roles[0]

assert role_counts["train"] == 24895
assert role_counts[validation_role] == 6250

records = [
    r for r in population
    if r["fold_roles"][0] in ("train", validation_role)
]

assert len(records) == 31145
assert all(
    r["fold_roles"][0] in ("train", validation_role)
    for r in records
)

print("Validation role:", validation_role)
print("[PASS] Exact development population verified")


targets = defaultdict(dict)

for r in records:

    pid = r["problem_id"]

    for side in ("left", "right"):

        sid = r[side + "_id"]

        item = {
            "problem_id": pid,
            "submission_id": sid,
            "language": r["language"],
            "source_sha256": r[side + "_sha256"],
            "role": r["fold_roles"][0]
        }

        if sid in targets[pid]:

            assert targets[pid][sid] == item

        targets[pid][sid] = item


expected = sum(
    len(v) for v in targets.values()
)

print("Development pairs:", len(records))
print("Original problems:", len(targets))
print("Submission contexts:", expected)

inventory = []
missing = []
schemas = Counter()

for index, (pid, wanted) in enumerate(
    sorted(targets.items()), start=1
):

    path = METADATA / f"{pid}.csv"

    assert path.is_file(), path

    found = set()

    with path.open(
        newline="",
        encoding="utf-8-sig"
    ) as f:

        reader = csv.DictReader(f)

        fields = reader.fieldnames or []

        schemas[tuple(fields)] += 1

        assert "submission_id" in fields
        assert "language" in fields
        assert "original_language" in fields

        for row in reader:

            sid = row["submission_id"]

            if sid not in wanted:
                continue

            assert sid not in found

            found.add(sid)

            item = dict(wanted[sid])

            item.update({
                "metadata_language":
                    row.get("language", ""),
                "original_language":
                    row.get("original_language", ""),
                "filename_ext":
                    row.get("filename_ext", ""),
                "metadata_status":
                    row.get("status", ""),
                "metadata_file": str(path)
            })

            inventory.append(item)

            if len(found) == len(wanted):
                break

    for sid in sorted(set(wanted) - found):

        missing.append(wanted[sid])

    if index % 250 == 0:

        print(
            f"Metadata problems: "
            f"{index}/{len(targets)}",
            flush=True
        )

save(
    OUTPUT / "missing_metadata.json",
    missing
)

assert not missing, (
    f"Missing metadata for {len(missing)} contexts"
)

assert len(inventory) == expected

lookup = {
    (r["problem_id"], r["submission_id"]): r
    for r in inventory
}

assert len(lookup) == expected

sample_inventory = load(
    AUDIT
    / "execution_feasibility_20261205_233307"
    / "sample_inventory.json"
)

counts = defaultdict(Counter)

candidate_counts = defaultdict(Counter)

blank_versions = Counter()

for r in inventory:

    language = r["language"]

    version = (
        r["original_language"].strip()
        or "[UNSPECIFIED]"
    )

    counts[language][version] += 1

    if version == "[UNSPECIFIED]":

        blank_versions[language] += 1

    if sample_inventory[r["problem_id"]]["status"] == (
        "candidate_available"
    ):

        candidate_counts[language][version] += 1

print("\n===== ORIGINAL LANGUAGE INVENTORY =====")

for language, versions in sorted(counts.items()):

    print(f"\n{language.upper()}")

    for version, n in versions.most_common():

        print(f"  {version:32s} {n:7d}")

print("\n===== EXECUTION-CANDIDATE LANGUAGE INVENTORY =====")

for language, versions in sorted(
    candidate_counts.items()
):

    print(f"\n{language.upper()}")

    for version, n in versions.most_common():

        print(f"  {version:32s} {n:7d}")

references = load(
    CALIBRATION / "private_reference/references.json"
)

comparison = load(
    BEHAVIOUR / "comparison.json"
)

error_ids = {
    r["program_id"]
    for r in comparison["runtime_errors"]
}

assert len(error_ids) == 4

calibration_metadata = []

for ref in references:

    for program in ref["programs"]:

        r = lookup[
            (
                ref["problem_id"],
                program["submission_id"]
            )
        ]

        item = dict(r)

        item["program_id"] = program["program_id"]

        item["runtime_error"] = (
            program["program_id"] in error_ids
        )

        calibration_metadata.append(item)

assert len(calibration_metadata) == 120

print("\n===== FOUR FAILED PROGRAMS: ORIGINAL RUNTIMES =====")

for r in calibration_metadata:

    if r["runtime_error"]:

        print(json.dumps({
            "problem_id": r["problem_id"],
            "submission_id": r["submission_id"],
            "original_language": r["original_language"],
            "metadata_language": r["metadata_language"],
            "metadata_status": r["metadata_status"]
        }, ensure_ascii=True))

print("\n===== SAMPLE POLICIES REQUIRING REVIEW =====")

problem_ids = {"p03776"}

for r in comparison["pair_results"]:

    if r["token_comparison"] in (
        "contradiction", "neither_matches"
    ):

        problem_ids.add(r["problem_id"])

for pid in sorted(problem_ids):

    print(pid)

with (OUTPUT / "runtime_inventory.jsonl").open(
    "w", encoding="utf-8"
) as f:

    for row in inventory:

        f.write(
            json.dumps(row, sort_keys=True) + "\n"
        )

save(
    OUTPUT / "calibration_runtime_metadata.json",
    calibration_metadata
)

save(
    OUTPUT / "priority_sample_review.json",
    sorted(problem_ids)
)

report = {
    "development_pairs": len(records),
    "submission_contexts": len(inventory),
    "metadata_problems": len(targets),
    "metadata_missing": len(missing),
    "metadata_schemas": [
        {
            "fields": list(fields),
            "files": n
        }
        for fields, n in schemas.items()
    ],
    "original_runtime_counts": {
        k: dict(v) for k, v in counts.items()
    },
    "candidate_runtime_counts": {
        k: dict(v) for k, v in candidate_counts.items()
    },
    "unspecified_versions": dict(blank_versions),
    "calibration_programs_reconciled": 120,
    "calibration_runtime_errors_reconciled": 4,
    "priority_review_problems": sorted(problem_ids),
    "runtime_inventory_sha256":
        hashlib.sha256(
            (OUTPUT / "runtime_inventory.jsonl").read_bytes()
        ).hexdigest(),
    "additional_programs_executed": 0,
    "test_evaluated": False
}

save(OUTPUT / "summary.json", report)

print("\n[PASS] Development runtime metadata reconciled")
print("[PASS] Calibration runtime failures traced")
print("[PASS] Original source files unchanged")
print("[PASS] No additional program execution")
print("[PASS] No held-out test evaluation")

print("Output:", OUTPUT)
