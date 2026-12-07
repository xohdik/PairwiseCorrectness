"""Recover intact execution records and retry unresolved jobs."""

import base64
import hashlib
import io
import json
import struct
import sys
import tarfile

from collections import Counter, defaultdict
from pathlib import Path


mode = sys.argv[1]

root, recovery = map(Path, sys.argv[2:])


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2) + "\n"
    )


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]


def write_rows(path, records):
    with path.open("w") as f:
        for r in records:
            f.write(
                json.dumps(r, sort_keys=True) + "\n"
            )


prep = load(root / "preparation.json")

assert prep["pairs"] == 600
assert prep["scheduled_programs"] == 1180

jobs = rows(root / "worker_bundle/jobs.jsonl")

inventory = {
    j["program_id"]: j for j in jobs
}

assert len(jobs) == len(inventory) == 1180


def validate_record(r, expected):

    assert r["type"] == "result"

    pid = r["program_id"]

    assert pid in expected

    assert r["language"] == (
        inventory[pid]["language"]
    )

    assert isinstance(r["status"], str)

    for key in ("compile", "execution"):

        stage = r.get(key)

        if stage is None:
            continue

        assert isinstance(stage, dict)

        total = 0

        for channel in ("stdout", "stderr"):

            data = base64.b64decode(
                stage[channel + "_base64"],
                validate=True
            )

            total += len(data)

        assert total <= 65536

    if r["status"] == "executed":

        execution = r["execution"]

        assert execution["exit_code"] == 0

        assert execution["termination"] == "completed"

    return pid


def prepare():

    valid = {}
    duplicates = set()
    malformed = []
    markers = []

    original = root / "results.jsonl"

    original_sha = sha(original.read_bytes())

    with original.open("rb") as f:

        for number, line in enumerate(f, 1):

            try:

                r = json.loads(line)

                if r.get("type") in (
                    "start", "finished", "fatal"
                ):

                    markers.append(r)
                    continue

                pid = validate_record(
                    r, inventory
                )

                if pid in valid:

                    duplicates.add(pid)
                    continue

                valid[pid] = r

            except Exception as exc:

                malformed.append({
                    "line_number": number,
                    "bytes": len(line),
                    "sha256": sha(line),
                    "error": str(exc)[:500]
                })

    for pid in duplicates:

        valid.pop(pid, None)

    starts = [
        r for r in markers
        if r["type"] == "start"
    ]

    assert len(starts) == 1

    assert starts[0]["physical_network_interfaces"] == []

    assert starts[0]["jobs"] == 1180

    missing = [
        j for j in jobs
        if j["program_id"] not in valid
    ]

    write_rows(
        recovery / "recovered_valid.jsonl",
        valid.values()
    )

    write_rows(
        recovery / "missing_jobs.jsonl",
        missing
    )

    save(
        recovery / "malformed_records.json",
        malformed
    )

    report = {
        "original_results_sha256": original_sha,
        "scheduled_programs": len(jobs),
        "valid_records_recovered": len(valid),
        "malformed_records": len(malformed),
        "duplicate_ids": len(duplicates),
        "programs_requiring_retry": len(missing),
        "original_markers": markers
    }

    save(recovery / "recovery_plan.json", report)

    print(json.dumps(report, indent=2))

    if not missing:

        print("[PASS] No programs require re-execution")
        return

    print("===== PREPARE RETRY-ONLY PAYLOAD =====")

    original_archive = (
        root / "worker_bundle.tar.gz"
    )

    assert sha(original_archive.read_bytes()) == (
        prep["worker_bundle_sha256"]
    )

    worker = root / "worker_bundle"

    archive = recovery / "worker_bundle.tar.gz"

    with tarfile.open(archive, "w:gz") as t:

        data = "".join(
            json.dumps(j) + "\n"
            for j in missing
        ).encode()

        member = tarfile.TarInfo(
            "worker_bundle/jobs.jsonl"
        )

        member.size = len(data)

        t.addfile(member, io.BytesIO(data))

        t.add(
            worker / "environment.json",
            arcname="worker_bundle/environment.json"
        )

        for j in missing:

            for filename, hashfield in (
                ("source_file", "source_sha256"),
                ("input_file", "input_sha256")
            ):

                relative = j[filename]

                path = worker / relative

                assert sha(path.read_bytes()) == (
                    j[hashfield]
                )

                t.add(
                    path,
                    arcname="worker_bundle/" + relative
                )

    data = archive.read_bytes()

    config = load(root / "scripts/config.json")

    config["bundle_sha256"] = sha(data)

    config["expected_jobs"] = len(missing)

    save(
        recovery / "scripts/config.json",
        config
    )

    payload = struct.pack("<Q", len(data)) + data

    payload += b"\0" * ((-len(payload)) % 512)

    (recovery / "input.raw").write_bytes(payload)

    print("[PASS] Original results preserved")
    print("[PASS] Only unresolved jobs scheduled")


def reconcile():

    plan = load(recovery / "recovery_plan.json")

    assert sha(
        (root / "results.jsonl").read_bytes()
    ) == plan["original_results_sha256"]

    good = rows(
        recovery / "recovered_valid.jsonl"
    )

    results = {}

    for r in good:

        pid = validate_record(r, inventory)

        assert pid not in results

        results[pid] = r

    missing = {
        j["program_id"]
        for j in rows(
            recovery / "missing_jobs.jsonl"
        )
    }

    assert set(results).isdisjoint(missing)

    assert set(results) | missing == set(inventory)

    if missing:

        retry = rows(recovery / "results.jsonl")

        assert retry[0]["type"] == "start"

        assert retry[0][
            "physical_network_interfaces"
        ] == []

        assert retry[0]["jobs"] == len(missing)

        assert retry[-1]["type"] == "finished"

        assert retry[-1]["completed"] == len(missing)

        recovered_ids = set()

        for r in retry[1:-1]:

            pid = validate_record(r, missing)

            assert pid not in recovered_ids
            assert pid not in results

            results[pid] = r

            recovered_ids.add(pid)

        assert recovered_ids == missing

    assert len(results) == 1180

    assert set(results) == set(inventory)

    write_rows(
        recovery / "merged_results.jsonl",
        [results[j["program_id"]] for j in jobs]
    )

    reference = (
        root / "private_reference/references.json"
    )

    assert sha(reference.read_bytes()) == (
        prep["reference_sha256"]
    )

    refs = load(reference)

    assert len(refs) == 600

    status = defaultdict(Counter)
    verdicts = defaultdict(Counter)
    outcomes = defaultdict(Counter)
    exact_outcomes = Counter()

    pair_rows = []
    seen = set()

    def compare(a, b, accepted):

        if a is None or b is None:
            return "incomplete"

        if a and b:
            return "both_match"

        if not a and not b:
            return "neither_matches"

        side = "left" if a else "right"

        return (
            "agreement" if side == accepted
            else "contradiction"
        )

    for ref in refs:

        lang = ref["language"]

        expected = (
            root / "private_reference"
            / ref["expected_file"]
        ).read_bytes()

        assert sha(expected) == (
            ref["expected_sha256"]
        )

        row = {}

        for p in ref["programs"]:

            pid = p["program_id"]
            side = p["side"]

            assert pid not in seen

            seen.add(pid)

            verdict = (
                "accepted"
                if side == ref["accepted_side"]
                else "wrong_answer"
            )

            exact = token = None

            if not p["execution_eligible"]:

                state = p["runtime_policy"]

                assert pid not in results

            else:

                r = results[pid]

                assert r["language"] == lang

                state = r["status"]

                if state == "executed":

                    data = base64.b64decode(
                        r["execution"]["stdout_base64"],
                        validate=True
                    )

                    exact = data == expected

                    token = (
                        data.split() == expected.split()
                    )

            status[lang][state] += 1

            verdicts[verdict][
                state if token is None
                else "token_match" if token
                else "token_mismatch"
            ] += 1

            row[side] = {
                "program_id": pid,
                "status": state,
                "verdict": verdict,
                "exact_match": exact,
                "token_match": token,
                "original_language":
                    p["original_language"],
                "runtime_policy":
                    p["runtime_policy"]
            }

        a = row["left"]
        b = row["right"]

        token_result = compare(
            a["token_match"],
            b["token_match"],
            ref["accepted_side"]
        )

        exact_result = compare(
            a["exact_match"],
            b["exact_match"],
            ref["accepted_side"]
        )

        outcomes[lang][token_result] += 1

        exact_outcomes[exact_result] += 1

        pair_rows.append({
            "pair_id": ref["pair_id"],
            "problem_id": ref["problem_id"],
            "component_id": ref["component_id"],
            "language": lang,
            "accepted_side": ref["accepted_side"],
            "outcomes": row,
            "token_comparison": token_result,
            "exact_comparison": exact_result
        })

    assert len(seen) == 1200

    total = Counter()

    print("\n===== EXECUTION BY LANGUAGE =====")

    for lang, counts in sorted(status.items()):

        assert sum(counts.values()) == 200

        print(lang, dict(counts))

    print("\n===== EXECUTION BY VERDICT =====")

    for verdict, counts in sorted(verdicts.items()):

        assert sum(counts.values()) == 600

        print(verdict, dict(counts))

    print("\n===== PAIR OUTCOMES =====")

    for lang, counts in sorted(outcomes.items()):

        assert sum(counts.values()) == 100

        total.update(counts)

        print(lang, dict(counts))

    assert sum(total.values()) == 600

    resolved = (
        total["agreement"] + total["contradiction"]
    )

    successful = sum(
        c["executed"] for c in status.values()
    )

    metrics = {
        "selected_pairs": 600,
        "selected_programs": 1200,
        "scheduled_programs": 1180,
        "unsupported_programs": 20,
        "recovered_original_records": len(good),
        "retried_programs": len(missing),
        "successfully_executed": successful,
        "execution_coverage": successful / 1200,
        "execution_success_among_scheduled":
            successful / 1180,
        "candidate_discrimination_rate":
            resolved / 600,
        "conditional_verdict_agreement":
            total["agreement"] / resolved
            if resolved else None,
        "correct_candidate_resolution_rate":
            total["agreement"] / 600
    }

    report = {
        "metrics": metrics,
        "status_by_language": {
            k: dict(v) for k, v in status.items()
        },
        "outcomes_by_verdict": {
            k: dict(v) for k, v in verdicts.items()
        },
        "pair_outcomes_by_language": {
            k: dict(v) for k, v in outcomes.items()
        },
        "token_comparison": dict(total),
        "exact_comparison": dict(exact_outcomes),
        "pair_results": pair_rows,
        "merged_results_sha256": sha(
            (recovery / "merged_results.jsonl")
            .read_bytes()
        ),
        "sample_semantics_reviewed": False,
        "final_behavioural_scoring": False,
        "training_partition_only": True,
        "test_evaluated": False
    }

    save(recovery / "comparison.json", report)

    print("\n===== TOKEN COMPARISON =====")
    print(dict(total))

    print("\n===== EXACT COMPARISON =====")
    print(dict(exact_outcomes))

    print("\n===== BEHAVIOURAL METRICS =====")
    print(json.dumps(metrics, indent=2))

    print("[PASS] All 1180 scheduled records reconciled")
    print("[PASS] All 600 pairs reconciled")
    print("[PASS] Unsupported programs retained")
    print("[PASS] Original execution records preserved")
    print("[PASS] No held-out evaluation")


if mode == "prepare":
    prepare()
elif mode == "reconcile":
    reconcile()
else:
    raise ValueError(mode)
