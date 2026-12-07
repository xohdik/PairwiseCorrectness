"""Prepare a label-blind training-only execution calibration."""
import os as _pairwise_os

import argparse
import hashlib
import json
import tarfile

from collections import Counter
from pathlib import Path

import natural_split_pilot as natural
import controlled_leakage_pilot as base


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

FEASIBILITY = (
    AUDIT / "execution_feasibility_20261205_233307"
)

RESOURCE = (
    AUDIT / "execution_resource_audit_20261205_234336"
)

SOURCE_ROOT = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/data')
)

DESCRIPTION_ROOT = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/problem_descriptions')
)

LANGUAGES = (
    "python", "c", "cpp",
    "java", "ruby", "javascript"
)

EXTENSIONS = {
    "python": ".py",
    "c": ".c",
    "cpp": ".cpp",
    "java": ".java",
    "ruby": ".rb",
    "javascript": ".js"
}

SEED = 2026

PAIRS_PER_LANGUAGE = 10


def digest(data):

    return hashlib.sha256(data).hexdigest()


def sha(path):

    return digest(path.read_bytes())


def load(path):

    return json.loads(path.read_text())


def save(path, value):

    path.write_text(
        json.dumps(
            value, indent=2, sort_keys=True
        ) + "\n",
        encoding="utf-8"
    )


def rank(*values):

    return digest(
        json.dumps(
            [SEED, *values],
            separators=(",", ":")
        ).encode()
    )


def sample_bytes(record):

    path = Path(record["path"])

    data = path.read_bytes()

    assert len(data) == record["bytes"]

    assert digest(data) == record["sha256"]

    return data


def source_bytes(r, side, sources):

    expected = r[side + "_sha256"]

    canonical = sources[expected]

    assert digest(
        canonical.encode("utf-8")
    ) == expected

    location = Path(r[side + "_source"])

    candidates = [
        location,
        SOURCE_ROOT / location
    ]

    for path in candidates:

        if not path.is_file():
            continue

        raw = path.read_bytes()

        text = raw.decode(
            "utf-8", errors="strict"
        )

        if digest(
            text.strip().encode("utf-8")
        ) == expected:

            assert text.strip() == canonical

            return raw, str(path)

    raise RuntimeError(
        f"Original source cannot be verified: "
        f"{r['pair_id']} {side} {location}"
    )


def run(output):

    feasibility = load(
        FEASIBILITY / "summary.json"
    )

    resource = load(
        RESOURCE / "summary.json"
    )

    assert feasibility[
        "dataset_programs_executed"
    ] == 0

    assert resource[
        "all_selected_fixtures_passed"
    ] is True

    assert resource[
        "resource_limits_verified"
    ] is True

    assert resource[
        "dataset_programs_executed"
    ] == 0

    sample_path = (
        FEASIBILITY / "sample_inventory.json"
    )

    assert sha(sample_path) == (
        feasibility["sample_inventory_sha256"]
    )

    samples = load(sample_path)

    populations = natural.load_all()

    sources, roles = base.load_source_inventory()

    records = [
        r for r in populations[1]
        if r["fold_roles"][0] == "train"
    ]

    assert len(records) == 24895

    selected = []

    for language in LANGUAGES:

        candidates = [
            r for r in records
            if r["language"] == language
            and samples[r["problem_id"]]["status"]
                == "candidate_available"
        ]

        candidates.sort(
            key=lambda r: rank(
                "calibration",
                language,
                r["pair_id"]
            )
        )

        seen_problems = set()

        count = 0

        for r in candidates:

            pid = r["problem_id"]

            if pid in seen_problems:
                continue

            seen_problems.add(pid)

            selected.append(r)

            count += 1

            if count == PAIRS_PER_LANGUAGE:
                break

        assert count == PAIRS_PER_LANGUAGE

    assert len(selected) == 60

    assert len({
        r["pair_id"] for r in selected
    }) == 60

    output.mkdir(
        parents=True, exist_ok=False
    )

    worker = output / "worker_bundle"
    private = output / "private_reference"
    review = output / "sample_review"

    worker.mkdir()
    private.mkdir(mode=0o700)
    review.mkdir()

    jobs = []

    references = []

    sample_reviews = {}

    expected_files = set()

    for r in selected:

        pid = r["problem_id"]

        language = r["language"]

        sample = samples[pid]

        inp = sample_bytes(sample["input"])

        expected = sample_bytes(
            sample["expected_output"]
        )

        anonymous_pair = rank(
            "anonymous_pair",
            r["pair_id"]
        )[:24]

        ref = {
            "anonymous_pair": anonymous_pair,
            "original_pair_id": r["pair_id"],
            "problem_id": pid,
            "component_id": r["component_id"],
            "language": language,
            "role": "train",
            "label": r["label"],
            "expected_output_sha256":
                digest(expected),
            "programs": []
        }

        expected_name = (
            anonymous_pair + ".expected.txt"
        )

        expected_path = private / expected_name

        expected_path.write_bytes(expected)

        ref["expected_output_file"] = (
            expected_name
        )

        expected_files.add(expected_name)

        for side in ("left", "right"):

            source_hash = r[side + "_sha256"]

            assert roles[source_hash] == "train"

            raw, original_path = source_bytes(
                r, side, sources
            )

            program_id = rank(
                "anonymous_program",
                anonymous_pair, side
            )[:24]

            directory = worker / program_id

            directory.mkdir()

            filename = (
                "program" + EXTENSIONS[language]
            )

            (directory / filename).write_bytes(raw)

            (directory / "input.txt").write_bytes(inp)

            jobs.append({
                "program_id": program_id,
                "language": language,
                "source_file":
                    f"{program_id}/{filename}",
                "input_file":
                    f"{program_id}/input.txt",
                "source_sha256": digest(raw),
                "input_sha256": digest(inp),
                "source_bytes": len(raw),
                "input_bytes": len(inp)
            })

            ref["programs"].append({
                "program_id": program_id,
                "side": side,
                "submission_id": r[side + "_id"],
                "raw_source_sha256": digest(raw),
                "canonical_source_sha256":
                    source_hash,
                "original_source_path":
                    original_path
            })

        references.append(ref)

        if pid not in sample_reviews:

            directory = review / pid

            directory.mkdir()

            (directory / "input.txt").write_bytes(
                inp
            )

            (directory / "expected.txt").write_bytes(
                expected
            )

            description = (
                DESCRIPTION_ROOT / f"{pid}.html"
            )

            description_hash = None

            if description.is_file():

                content = description.read_bytes()

                # Retain as inert text for offline review.

                (directory / "description.html.txt").write_bytes(
                    content
                )

                description_hash = digest(content)

            sample_reviews[pid] = {
                "problem_id": pid,
                "input_sha256": digest(inp),
                "expected_output_sha256":
                    digest(expected),
                "description_sha256":
                    description_hash,
                "sample_validity": "pending_review",
                "comparison_policy": "pending_review",
                "floating_point_tolerance": None,
                "multiple_valid_outputs": None,
                "interactive_problem": None,
                "review_notes": None
            }

    # Shuffle job order deterministically so that
    # adjacent jobs need not belong to the same pair.

    jobs.sort(
        key=lambda r: rank(
            "job_order", r["program_id"]
        )
    )

    assert len(jobs) == 120

    assert len({
        r["program_id"] for r in jobs
    }) == 120

    assert len(expected_files) == 60

    with (worker / "jobs.jsonl").open("w") as f:

        for job in jobs:

            assert "label" not in job
            assert "expected_output" not in job
            assert "problem_id" not in job

            f.write(
                json.dumps(
                    job, sort_keys=True
                ) + "\n"
            )

    save(
        private / "references.json",
        references
    )

    save(
        review / "review_manifest.json",
        sample_reviews
    )

    for job in jobs:

        assert sha(
            worker / job["source_file"]
        ) == job["source_sha256"]

        assert sha(
            worker / job["input_file"]
        ) == job["input_sha256"]

    image = resource["image_id"]

    save(
        worker / "environment.json",
        {
            "image_id": image,
            "container_flags":
                resource["container_flags"],
            "compile_timeout_seconds": 30,
            "execution_timeout_seconds": 5,
            "maximum_output_bytes": 65536,
            "provisional_protocol": True,
            "dataset_programs_executed": 0
        }
    )

    archive = output / "worker_bundle.tar.gz"

    with tarfile.open(
        archive, "w:gz"
    ) as tar:

        tar.add(
            worker,
            arcname="worker_bundle"
        )

    counts = Counter(
        r["language"] for r in selected
    )

    report = {
        "purpose":
            "label_blind_execution_calibration",
        "selection_seed": SEED,
        "selection_partition": "train",
        "reuse_limit": 1,
        "selected_pairs": len(selected),
        "selected_programs": len(jobs),
        "unique_problems": len(sample_reviews),
        "pairs_by_language": dict(counts),
        "original_source_bytes_retained": True,
        "canonical_source_hashes_verified": True,
        "expected_outputs_withheld_from_worker": True,
        "verdicts_withheld_from_worker": True,
        "resource_audit_sha256":
            sha(RESOURCE / "summary.json"),
        "feasibility_audit_sha256":
            sha(FEASIBILITY / "summary.json"),
        "worker_bundle_sha256": sha(archive),
        "private_reference_sha256":
            sha(private / "references.json"),
        "sample_review_completed": False,
        "dataset_programs_executed": 0,
        "validation_used": False,
        "test_evaluated": False
    }

    save(
        output / "summary.json",
        report
    )

    print("\n===== CALIBRATION POPULATION =====")

    for language in LANGUAGES:

        print(
            f"{language:12s} "
            f"pairs={counts[language]:2d} "
            f"programs={2*counts[language]:2d}"
        )

    print("Unique problems:", len(sample_reviews))

    print("[PASS] Deterministic training-only selection")
    print("[PASS] Original source bytes retained")
    print("[PASS] All source and input hashes verified")
    print("[PASS] Expected outputs stored separately")
    print("[PASS] Verdict labels stored separately")
    print("[PASS] Portable worker bundle created")
    print("[PASS] No dataset programs executed")
    print("[PASS] No validation or held-out evaluation")

    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output",
        type=Path,
        required=True
    )

    run(p.parse_args().output)
