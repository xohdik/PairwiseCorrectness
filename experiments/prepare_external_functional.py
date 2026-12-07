"""Prepare isolated HumanEvalFix functional verification."""

import hashlib
import json
import sys

from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq

from huggingface_hub import snapshot_download

ROOT = Path(sys.argv[1])
EXT = Path(sys.argv[2])

REPO = "bigcode/humanevalpack"

REVISION = (
    "d8fe1056edad58d1bdbfedc8640d0985e8e44b85"
)

LANGUAGES = {
    "python": "python",
    "cpp": "cpp",
    "java": "java",
    "js": "javascript"
}

FILENAMES = {
    "python": "test.py",
    "cpp": "test.cpp",
    "java": "Main.java",
    "javascript": "test.js"
}


def sha(data):

    return hashlib.sha256(data).hexdigest()


def file_sha(path):

    return sha(path.read_bytes())


def load(path):

    return json.loads(path.read_text())


def rows(path):

    return [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]


def save(path,value):

    path.write_text(
        json.dumps(
            value,indent=2,
            sort_keys=True,
            allow_nan=False
        )+"\n"
    )


def write_rows(path,records):

    with path.open("w") as f:

        for row in records:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    allow_nan=False
                )+"\n"
            )


print("===== VERIFY EXTERNAL POPULATION =====")

protocol = load(
    EXT/"external_protocol.json"
)

assert protocol["revision"] == REVISION

assert file_sha(
    EXT/"external_inputs.jsonl"
) == protocol["inputs_sha256"]

assert file_sha(
    EXT/"external_reference.jsonl"
) == protocol["reference_sha256"]

inputs = rows(
    EXT/"external_inputs.jsonl"
)

references = rows(
    EXT/"external_reference.jsonl"
)

assert len(inputs) == 656
assert len(references) == 656

reference_by_id = {
    r["pair_id"]:r
    for r in references
}

input_by_task = {
    r["task_id"]:r
    for r in inputs
}

assert len(reference_by_id) == 656
assert len(input_by_task) == 656

print("[PASS] Existing external inputs verified")

snapshot = Path(snapshot_download(
    repo_id=REPO,
    repo_type="dataset",
    revision=REVISION,
    local_files_only=True
))

assert snapshot.name == REVISION

for filename,digest in (
    protocol["source_files"].items()
):

    assert file_sha(
        snapshot/filename
    ) == digest

print("[PASS] Original dataset fingerprints verified")

tasks = []
private = []
coverage = Counter()

seen_pairs = set()
seen_programs = set()

print("===== BUILD TEST PROGRAMS =====")

for config,language in LANGUAGES.items():

    dataset = []

    for path in sorted(
        (snapshot/config).glob(
            "test-*.parquet"
        )
    ):

        dataset.extend(
            pq.read_table(path).to_pylist()
        )

    assert len(dataset) == 164

    for row in dataset:

        original = input_by_task[
            row["task_id"]
        ]

        pair_id = original["pair_id"]

        reference = reference_by_id[pair_id]

        assert pair_id not in seen_pairs

        seen_pairs.add(pair_id)

        assert original["language"] == language

        assert row["test"].strip()

        test_sha = sha(
            row["test"].encode("utf-8")
        )

        assert test_sha == (
            reference["test_sha256"]
        )

        correct = (
            row["prompt"]
            + row["canonical_solution"]
        )

        buggy = (
            row["prompt"]
            + row["buggy_solution"]
        )

        if reference["label"] == 1:

            candidates = {
                "left":buggy,
                "right":correct
            }

        else:

            candidates = {
                "left":correct,
                "right":buggy
            }

        for side,source in candidates.items():

            assert source.strip() == (
                original[side]
            )

            source_sha = sha(
                source.strip().encode("utf-8")
            )

            assert source_sha == (
                reference[side+"_sha256"]
            )

            # Match the official harness:
            # candidate followed by supplied tests.

            test_program = (
                source+"\n"+row["test"]
            )

            program_id = sha(
                (
                    "external-functional-v1:"
                    +pair_id+":"+side
                ).encode()
            )

            assert program_id not in seen_programs

            seen_programs.add(program_id)

            relative = (
                Path("programs")
                /program_id
                /FILENAMES[language]
            )

            destination = (
                ROOT/"bundle"/relative
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=False
            )

            destination.write_bytes(
                test_program.encode("utf-8")
            )

            program_sha = file_sha(destination)

            tasks.append({
                "program_id":program_id,
                "language":language,
                "source_file":str(relative),
                "source_sha256":program_sha,
                "source_bytes":
                    destination.stat().st_size
            })

            expected_pass = (
                (side=="right")
                == bool(reference["label"])
            )

            private.append({
                "program_id":program_id,
                "pair_id":pair_id,
                "task_id":row["task_id"],
                "component_id":
                    reference["component_id"],
                "language":language,
                "side":side,
                "expected_pass":
                    expected_pass,
                "candidate_sha256":source_sha,
                "test_sha256":test_sha,
                "combined_source_sha256":
                    program_sha
            })

            coverage[language]+=1

    print(
        "[PASS]",language,
        "328 test programs prepared"
    )

assert len(tasks)==1312
assert len(private)==1312
assert len(seen_pairs)==656

assert sum(
    r["expected_pass"]
    for r in private
)==656

tasks.sort(
    key=lambda r:r["program_id"]
)

private.sort(
    key=lambda r:r["program_id"]
)

write_rows(
    ROOT/"bundle"/"tasks.jsonl",
    tasks
)

write_rows(
    ROOT/"private_reference"/"references.jsonl",
    private
)

print("===== VERIFY PREPARED TEST PROGRAMS =====")

for task in tasks:

    path = (
        ROOT/"bundle"/task["source_file"]
    )

    assert path.is_file()

    assert file_sha(path)==(
        task["source_sha256"]
    )

    assert path.stat().st_size==(
        task["source_bytes"]
    )

manifest = {
    "dataset":REPO,
    "dataset_revision":REVISION,
    "external_pairs":656,
    "programs":1312,
    "task_families":164,
    "expected_pass_programs":656,
    "expected_fail_programs":656,
    "programs_by_language":
        dict(coverage),
    "candidate_source_alignment_verified":True,
    "original_test_hashes_verified":True,
    "correctness_labels_in_worker_manifest":
        False,
    "test_program_construction":
        "raw_prompt_plus_solution_newline_test",
    "tasks_sha256":file_sha(
        ROOT/"bundle"/"tasks.jsonl"
    ),
    "reference_sha256":file_sha(
        ROOT/"private_reference"/"references.jsonl"
    ),
    "programs_executed":0,
    "gpu_used":False,
    "codenet_held_out_test_evaluated":False
}

save(
    ROOT/"preparation.json",
    manifest
)

print(json.dumps(manifest,indent=2))

print("[PASS] All 1312 source programs verified")
print("[PASS] All 656 reference test suites verified")
print("[PASS] Correctness labels separated from worker tasks")
print("[PASS] No candidate execution on host")
