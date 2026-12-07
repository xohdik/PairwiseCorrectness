"""Prepare 600 training pairs with metadata-aware execution eligibility."""

import hashlib
import json
import struct
import sys
import tarfile

from collections import Counter, defaultdict
from pathlib import Path

import natural_split_pilot as natural
import controlled_leakage_pilot as base
import prepare_execution_calibration as prep


run, vm, cal, meta = map(Path, sys.argv[1:])


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n"
    )


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]


ms = load(meta / "summary.json")

inventory = meta / "runtime_inventory.jsonl"

assert sha(inventory.read_bytes()) == (
    ms["runtime_inventory_sha256"]
)

runtime = {
    (r["problem_id"], r["submission_id"]): r
    for r in rows(inventory)
}

assert len(runtime) == 62290

resource = load(vm / "resource_audit/summary.json")

assert resource["resource_limits_verified"]

guest = load(
    vm / "transfer/guest_content_verification.json"
)

population = natural.load_all()[1]

training = [
    r for r in population
    if r["fold_roles"][0] == "train"
]

assert len(training) == 24895

sources, roles = base.load_source_inventory()

sample_path = (
    prep.FEASIBILITY / "sample_inventory.json"
)

feasibility = load(prep.FEASIBILITY / "summary.json")

assert sha(sample_path.read_bytes()) == (
    feasibility["sample_inventory_sha256"]
)

samples = load(sample_path)

old_problems = {
    r["problem_id"]
    for r in load(
        cal / "private_reference/references.json"
    )
}


def rank(*values):
    return sha(json.dumps(
        [2026, "expanded-v1", *values],
        separators=(",", ":")
    ).encode())


def runtime_policy(language, original):

    version = original.strip().lower()

    if language != "python":
        return "execute_approximate_runtime"

    if version.startswith("pypy2") or (
        version.startswith("python (2.")
    ):
        return "unsupported_legacy_python"

    if version in ("python", ""):
        return "ambiguous_python_version"

    if version.startswith("pypy3"):
        return "execute_cpython_for_pypy3"

    if (
        version.startswith("python3")
        or version.startswith("python (3.")
    ):
        return "execute_python3"

    return "unrecognized_python_version"


selected = []

for lang in prep.LANGUAGES:

    candidates = [
        r for r in training
        if r["language"] == lang
        and r["problem_id"] not in old_problems
        and samples[r["problem_id"]]["status"]
            == "candidate_available"
    ]

    candidates.sort(
        key=lambda r: rank(lang, r["pair_id"])
    )

    seen = set()
    count = 0

    for r in candidates:

        pid = r["problem_id"]

        if pid in seen:
            continue

        seen.add(pid)
        selected.append(r)

        count += 1

        if count == 100:
            break

    assert count == 100, (lang, count)

assert len(selected) == 600

worker = run / "worker_bundle"

worker.mkdir()

private = run / "private_reference"

references = []
jobs = []

policy_counts = defaultdict(Counter)

for r in selected:

    pid = r["problem_id"]
    lang = r["language"]

    sample = samples[pid]

    inp = prep.sample_bytes(sample["input"])

    expected = prep.sample_bytes(
        sample["expected_output"]
    )

    anonymous_pair = rank(
        "pair", r["pair_id"]
    )[:24]

    expected_file = anonymous_pair + ".expected.txt"

    (private / expected_file).write_bytes(expected)

    accepted_side = next(
        side for side in ("left", "right")
        if r[side + "_id"] == r["accepted_id"]
    )

    ref = {
        "pair_id": r["pair_id"],
        "problem_id": pid,
        "component_id": r["component_id"],
        "language": lang,
        "accepted_side": accepted_side,
        "expected_file": expected_file,
        "expected_sha256": sha(expected),
        "programs": []
    }

    for side in ("left", "right"):

        sid = r[side + "_id"]

        original = runtime[(pid, sid)]

        assert original["role"] == "train"

        assert original["source_sha256"] == (
            r[side + "_sha256"]
        )

        version = original["original_language"]

        policy = runtime_policy(lang, version)

        policy_counts[lang][policy] += 1

        program_id = rank(
            "program", anonymous_pair, side
        )[:24]

        raw, _ = prep.source_bytes(
            r, side, sources
        )

        assert roles[r[side + "_sha256"]] == "train"

        eligible = policy.startswith("execute_")

        ref["programs"].append({
            "program_id": program_id,
            "side": side,
            "submission_id": sid,
            "original_language": version,
            "runtime_policy": policy,
            "execution_eligible": eligible,
            "source_sha256": sha(raw)
        })

        if not eligible:
            continue

        directory = worker / program_id

        directory.mkdir()

        filename = "program" + prep.EXTENSIONS[lang]

        (directory / filename).write_bytes(raw)
        (directory / "input.txt").write_bytes(inp)

        jobs.append({
            "program_id": program_id,
            "language": lang,
            "source_file": f"{program_id}/{filename}",
            "input_file": f"{program_id}/input.txt",
            "source_sha256": sha(raw),
            "input_sha256": sha(inp)
        })

    references.append(ref)

jobs.sort(
    key=lambda r: rank("job-order", r["program_id"])
)

assert len({r["program_id"] for r in jobs}) == len(jobs)

with (worker / "jobs.jsonl").open("w") as f:
    for job in jobs:
        f.write(json.dumps(job) + "\n")

save(
    private / "references.json",
    references
)

save(
    worker / "environment.json",
    {
        "container_flags": resource["container_flags"]
    }
)

archive = run / "worker_bundle.tar.gz"

with tarfile.open(archive, "w:gz") as tar:
    tar.add(worker, arcname="worker_bundle")

data = archive.read_bytes()

config = {
    "bundle_sha256": sha(data),
    "guest_image_id": guest["image_id"],
    "container_flags": resource["container_flags"],
    "expected_jobs": len(jobs)
}

save(run / "scripts/config.json", config)

payload = struct.pack("<Q", len(data)) + data

payload += b"\0" * ((-len(payload)) % 512)

(run / "input.raw").write_bytes(payload)

report = {
    "pairs": len(selected),
    "selected_programs": 1200,
    "scheduled_programs": len(jobs),
    "unsupported_programs": 1200 - len(jobs),
    "distinct_problems": len({
        r["problem_id"] for r in selected
    }),
    "runtime_policies": {
        k: dict(v) for k, v in policy_counts.items()
    },
    "worker_bundle_sha256": sha(data),
    "reference_sha256": sha(
        (private / "references.json").read_bytes()
    ),
    "calibration_problems_excluded": True,
    "training_partition_only": True,
    "test_evaluated": False
}

save(run / "preparation.json", report)

print(json.dumps(report, indent=2))

print("[PASS] Expanded label-blind population prepared")
