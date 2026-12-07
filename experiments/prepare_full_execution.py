"""Prepare full development execution in resumable batches."""

import hashlib
import io
import json
import struct
import sys
import tarfile

from collections import Counter
from pathlib import Path

import natural_split_pilot as natural
import controlled_leakage_pilot as base
import prepare_execution_calibration as prep


run, vm, meta = map(Path, sys.argv[1:])

BATCH_SIZE = 1200


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True)
        + "\n"
    )


def file_sha(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)

    return h.hexdigest()


def rank(*values):
    return sha(json.dumps(
        [2026, "full-execution-v1", *values],
        separators=(",", ":")
    ).encode())


def policy(lang, original):

    v = original.strip().lower()

    if lang != "python":
        return "execute_approximate_runtime"

    if v.startswith(("pypy2", "python (2.")):
        return "unsupported_legacy_python"

    if v in ("python", ""):
        return "ambiguous_python_version"

    if v.startswith("pypy3"):
        return "execute_cpython_for_pypy3"

    if v.startswith(("python3", "python (3.")):
        return "execute_python3"

    return "unrecognized_python_version"


metadata_summary = load(meta / "summary.json")

inventory_path = meta / "runtime_inventory.jsonl"

assert file_sha(inventory_path) == (
    metadata_summary["runtime_inventory_sha256"]
)

runtime = {}

with inventory_path.open() as f:

    for line in f:

        r = json.loads(line)

        key = (
            r["problem_id"], r["submission_id"]
        )

        assert key not in runtime

        runtime[key] = r

assert len(runtime) == 62290

resource = load(vm / "resource_audit/summary.json")

assert resource["resource_limits_verified"]

flags = resource["container_flags"]

feasibility = load(
    prep.FEASIBILITY / "summary.json"
)

sample_path = (
    prep.FEASIBILITY / "sample_inventory.json"
)

assert file_sha(sample_path) == (
    feasibility["sample_inventory_sha256"]
)

samples = load(sample_path)

population = natural.load_all()[1]

records = [
    r for r in population
    if r["fold_roles"][0] in (
        "train", "validation"
    )
]

assert len(records) == 31145

assert Counter(
    r["fold_roles"][0] for r in records
) == {
    "train": 24895,
    "validation": 6250
}

assert len({
    r["pair_id"] for r in records
}) == 31145

sources, roles = base.load_source_inventory()

records.sort(
    key=lambda r: rank("pair-order", r["pair_id"])
)

private = run / "private_reference"

jobs = []
contents = {}

batch_reports = []
counts = Counter()
program_ids = set()
sample_cache = {}


def flush():

    if not jobs:
        return

    index = len(batch_reports)

    batch = run / "batches" / f"batch_{index:03d}"

    batch.mkdir()
    (batch / "logs").mkdir()

    jobs.sort(
        key=lambda r: rank(
            "job-order", r["program_id"]
        )
    )

    environment = {
        "container_flags": flags,
        "expected_jobs": len(jobs)
    }

    files = dict(contents)

    files["jobs.jsonl"] = "".join(
        json.dumps(j, sort_keys=True) + "\n"
        for j in jobs
    ).encode()

    files["environment.json"] = (
        json.dumps(environment).encode()
    )

    archive = io.BytesIO()

    with tarfile.open(
        fileobj=archive, mode="w:gz"
    ) as tar:

        for relative, data in sorted(files.items()):

            info = tarfile.TarInfo(
                "worker_bundle/" + relative
            )

            info.size = len(data)
            info.mode = 0o600

            tar.addfile(info, io.BytesIO(data))

    data = archive.getvalue()

    assert len(data) <= 64 * 1024 * 1024

    digest = hashlib.sha256(data).digest()

    payload = (
        struct.pack("<Q", len(data))
        + digest
        + data
    )

    payload += b"\0" * ((-len(payload)) % 512)

    (batch / "input.raw").write_bytes(payload)

    report = {
        "batch": index,
        "jobs": len(jobs),
        "bundle_sha256": digest.hex(),
        "input_sha256": sha(payload),
        "programs": {
            j["program_id"]: j["language"]
            for j in jobs
        }
    }

    save(batch / "batch.json", report)

    batch_reports.append({
        "batch": index,
        "jobs": len(jobs),
        "bundle_sha256": digest.hex()
    })

    print(
        f"Prepared batch {index:03d}: "
        f"{len(jobs)} programs",
        flush=True
    )

    jobs.clear()
    contents.clear()


references_path = private / "references.jsonl"

with references_path.open("w") as out:

    for r in records:

        pid = r["problem_id"]
        lang = r["language"]
        role = r["fold_roles"][0]

        available = (
            samples[pid]["status"]
            == "candidate_available"
        )

        counts["pairs"] += 1

        counts[
            "candidate_pairs" if available
            else "missing_sample_pairs"
        ] += 1

        ref = {
            "pair_id": r["pair_id"],
            "problem_id": pid,
            "component_id": r["component_id"],
            "language": lang,
            "role": role,
            "label": r["label"],
            "sample_available": available,
            "programs": []
        }

        if available:

            if pid not in sample_cache:

                sample = samples[pid]

                inp = prep.sample_bytes(
                    sample["input"]
                )

                expected = prep.sample_bytes(
                    sample["expected_output"]
                )

                expected_name = (
                    pid + ".expected.txt"
                )

                (private / expected_name).write_bytes(
                    expected
                )

                sample_cache[pid] = (
                    inp,
                    expected_name,
                    sha(expected)
                )

            inp, expected_name, expected_sha = (
                sample_cache[pid]
            )

            ref["expected_file"] = expected_name

            ref["expected_sha256"] = expected_sha

        if len(jobs) >= BATCH_SIZE - 1:
            flush()

        for side in ("left", "right"):

            sid = r[side + "_id"]

            item = runtime[(pid, sid)]

            assert item["role"] == role

            assert item["language"] == lang

            assert item["source_sha256"] == (
                r[side + "_sha256"]
            )

            accepted = sid == r["accepted_id"]

            assert item["metadata_status"] == (
                "Accepted" if accepted
                else "Wrong Answer"
            )

            version = item["original_language"]

            runtime_policy = (
                policy(lang, version)
                if available
                else "missing_sample"
            )

            program_id = rank(
                "program", r["pair_id"], side
            )[:24]

            assert program_id not in program_ids

            program_ids.add(program_id)

            eligible = runtime_policy.startswith(
                "execute_"
            )

            counts[runtime_policy] += 1

            p = {
                "program_id": program_id,
                "submission_id": sid,
                "side": side,
                "verdict": (
                    "accepted" if accepted
                    else "wrong_answer"
                ),
                "canonical_source_sha256":
                    r[side + "_sha256"],
                "original_language": version,
                "runtime_policy": runtime_policy,
                "execution_eligible": eligible
            }

            if eligible:

                raw, _ = prep.source_bytes(
                    r, side, sources
                )

                source_file = (
                    program_id + "/program"
                    + prep.EXTENSIONS[lang]
                )

                input_file = (
                    program_id + "/input.txt"
                )

                contents[source_file] = raw
                contents[input_file] = inp

                jobs.append({
                    "program_id": program_id,
                    "language": lang,
                    "source_file": source_file,
                    "input_file": input_file,
                    "source_sha256": sha(raw),
                    "input_sha256": sha(inp)
                })

                p["raw_source_sha256"] = sha(raw)

            ref["programs"].append(p)

        out.write(
            json.dumps(ref, sort_keys=True)
            + "\n"
        )

flush()

assert counts["pairs"] == 31145

assert counts["candidate_pairs"] == 30645

assert counts["missing_sample_pairs"] == 500

assert len(program_ids) == 62290

scheduled = sum(
    r["jobs"] for r in batch_reports
)

assert scheduled == 60355, scheduled

assert sum(
    v for k, v in counts.items()
    if k.startswith("execute_")
) == scheduled

report = {
    "development_pairs": 31145,
    "development_program_contexts": 62290,
    "candidate_pairs": 30645,
    "candidate_program_contexts": 61290,
    "scheduled_programs": scheduled,
    "runtime_unsupported_programs": 935,
    "missing_sample_programs": 1000,
    "batches": len(batch_reports),
    "batch_inventory": batch_reports,
    "counts": dict(counts),
    "reference_sha256":
        file_sha(references_path),
    "metadata_sha256":
        file_sha(inventory_path),
    "sample_inventory_sha256":
        file_sha(sample_path),
    "validation_scored": False,
    "test_evaluated": False
}

save(run / "preparation.json", report)

print(json.dumps(report, indent=2))

print("[PASS] Full development population verified")
print("[PASS] Label-blind execution batches prepared")
print("[PASS] Unsupported contexts retained")
print("[PASS] No held-out test programs scheduled")

