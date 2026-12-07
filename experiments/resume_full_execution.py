"""Recover interrupted batches and continue full execution."""

import base64
import hashlib
import io
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import time

from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT, VM = map(Path, sys.argv[1:])

VERIFY = ROOT / "scripts/verify_batch.py"

PREP = json.loads(
    (ROOT / "preparation.json").read_text()
)

TEMPLATE = (
    ROOT / "scripts/boot_template.sh"
).read_text()

TEMPLATE_ROOT = (
    ROOT / "scripts/template_root.txt"
).read_text().strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(chunk)

    return h.hexdigest()


def load(path):
    return json.loads(path.read_text())


def save(path, value):

    path.write_text(
        json.dumps(
            value, indent=2, sort_keys=True
        ) + "\n"
    )


def record_checksum(record):

    return sha(
        json.dumps(
            record,
            sort_keys=True,
            separators=(",", ":")
        ).encode()
    )


def checked_record(line):

    record = json.loads(line)

    checksum = record.pop("record_sha256")

    assert checksum == record_checksum(record)

    record["record_sha256"] = checksum

    return record


def validate_result(record, expected):

    assert record["type"] == "result"

    pid = record["program_id"]

    assert pid in expected

    assert record["language"] == expected[pid]

    assert isinstance(record["status"], str)

    for key in ("compile", "execution"):

        stage = record.get(key)

        if stage is None:
            continue

        size = 0

        for channel in ("stdout", "stderr"):

            data = base64.b64decode(
                stage[channel + "_base64"],
                validate=True
            )

            size += len(data)

        assert size <= 65536

    if record["status"] == "executed":

        assert record["execution"][
            "exit_code"
        ] == 0

        assert record["execution"][
            "termination"
        ] == "completed"

    return pid


def verify(directory):

    result = subprocess.run(
        [
            sys.executable,
            str(VERIFY),
            str(directory)
        ],
        capture_output=True,
        text=True
    )

    if result.returncode == 0:

        print(result.stdout, flush=True)
        return True

    print(
        result.stderr[-2000:],
        flush=True
    )

    return False


def execute_vm(directory):

    manifest = load(
        directory / "batch.json"
    )

    assert file_sha(
        directory / "input.raw"
    ) == manifest["input_sha256"]

    assert not (
        directory / "results.jsonl"
    ).exists()

    disk = directory / "expanded.qcow2"

    assert not disk.exists()

    (directory / "logs").mkdir(
        exist_ok=True
    )

    subprocess.run([
        "qemu-img", "create",
        "-f", "qcow2",
        "-F", "qcow2",
        "-b", str(VM / "images/worker.qcow2"),
        str(disk)
    ], check=True)

    assert TEMPLATE_ROOT in TEMPLATE

    boot = TEMPLATE.replace(
        TEMPLATE_ROOT,
        str(directory)
    )

    assert "-net none" in boot
    assert "bootindex=1" in boot

    boot_file = directory / "boot.sh"

    boot_file.write_text(boot)
    boot_file.chmod(0o700)

    command = [
        "timeout",
        "--kill-after=10s",
        "40m",
        "sg", "kvm", "-c",
        f"bash '{boot_file}'"
    ]

    started = time.monotonic()

    logfile = directory / "logs/qemu.log"

    with logfile.open("wb") as log:

        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

        try:

            while process.poll() is None:

                result_file = (
                    directory / "results.jsonl"
                )

                count = 0

                if result_file.exists():

                    with result_file.open("rb") as f:

                        count = sum(
                            b'"type": "result"' in line
                            for line in f
                        )

                elapsed = int(
                    time.monotonic() - started
                )

                print(
                    f"{directory.name} | "
                    f"{count}/{manifest['jobs']} "
                    f"programs | {elapsed}s",
                    flush=True
                )

                time.sleep(20)

        finally:

            if process.poll() is None:

                os.killpg(
                    process.pid,
                    signal.SIGTERM
                )

                process.wait(timeout=30)

        if process.returncode != 0:

            raise RuntimeError(
                f"VM exit status {process.returncode}; "
                f"results retained in {directory}"
            )

    print("[PASS] Disposable VM stopped")


def read_partial(batch):

    manifest = load(batch / "batch.json")

    expected = manifest["programs"]

    good = {}

    markers = []

    started = False

    terminated = False

    with (batch / "results.jsonl").open("rb") as f:

        for number, line in enumerate(f, 1):

            # Stop rather than silently accept
            # any damaged or altered record.

            try:

                record = checked_record(line)

            except Exception as exc:

                raise RuntimeError(
                    f"Invalid checksum or JSON "
                    f"in {batch.name}, line {number}"
                ) from exc

            kind = record["type"]

            assert not terminated

            if kind == "start":

                assert not started

                assert record["jobs"] == len(expected)

                assert record[
                    "physical_network_interfaces"
                ] == []

                assert record["bundle_sha256"] == (
                    manifest["bundle_sha256"]
                )

                started = True

                markers.append(record)

            elif kind == "result":

                assert started

                pid = validate_result(
                    record, expected
                )

                assert pid not in good

                good[pid] = record

            elif kind in ("fatal", "finished"):

                assert started

                terminated = True

                markers.append(record)

            else:

                raise RuntimeError(
                    "Unexpected record type: " + kind
                )

    assert started

    missing = set(expected) - set(good)

    return good, missing, markers


def prepare_retry(batch, retry, missing):

    manifest = load(
        batch / "batch.json"
    )

    payload = (
        batch / "input.raw"
    ).read_bytes()

    assert sha(payload) == manifest["input_sha256"]

    size = struct.unpack(
        "<Q", payload[:8]
    )[0]

    expected_digest = payload[8:40]

    data = payload[40:40 + size]

    assert len(data) == size

    assert hashlib.sha256(data).digest() == (
        expected_digest
    )

    assert expected_digest.hex() == (
        manifest["bundle_sha256"]
    )

    with tarfile.open(
        fileobj=io.BytesIO(data),
        mode="r:gz"
    ) as original:

        def read(relative):

            member = original.getmember(
                "worker_bundle/" + relative
            )

            assert member.isfile()

            return original.extractfile(
                member
            ).read()

        original_jobs = [
            json.loads(line)
            for line in read(
                "jobs.jsonl"
            ).splitlines()
        ]

        assert len(original_jobs) == (
            manifest["jobs"]
        )

        assert {
            j["program_id"]: j["language"]
            for j in original_jobs
        } == manifest["programs"]

        jobs = [
            j for j in original_jobs
            if j["program_id"] in missing
        ]

        assert len(jobs) == len(missing)

        environment = json.loads(
            read("environment.json")
        )

        environment["expected_jobs"] = len(jobs)

        files = {
            "jobs.jsonl": "".join(
                json.dumps(j, sort_keys=True)
                + "\n"
                for j in jobs
            ).encode(),

            "environment.json": json.dumps(
                environment
            ).encode()
        }

        for j in jobs:

            for filename, hashfield in (
                ("source_file", "source_sha256"),
                ("input_file", "input_sha256")
            ):

                relative = j[filename]

                content = read(relative)

                assert sha(content) == j[hashfield]

                files[relative] = content

        archive = io.BytesIO()

        with tarfile.open(
            fileobj=archive,
            mode="w:gz"
        ) as t:

            for relative, content in sorted(
                files.items()
            ):

                info = tarfile.TarInfo(
                    "worker_bundle/" + relative
                )

                info.size = len(content)

                info.mode = 0o600

                t.addfile(
                    info, io.BytesIO(content)
                )

    data = archive.getvalue()

    digest = hashlib.sha256(data).digest()

    payload = (
        struct.pack("<Q", len(data))
        + digest
        + data
    )

    payload += b"\0" * ((-len(payload)) % 512)

    (retry / "input.raw").write_bytes(payload)

    save(
        retry / "batch.json",
        {
            "batch": manifest["batch"],
            "jobs": len(jobs),
            "bundle_sha256": digest.hex(),
            "input_sha256": sha(payload),
            "programs": {
                j["program_id"]: j["language"]
                for j in jobs
            }
        }
    )

    print(
        f"[PASS] Retry-only payload: "
        f"{len(jobs)} programs"
    )


def recover(batch):

    good, missing, markers = read_partial(batch)

    original_sha = file_sha(
        batch / "results.jsonl"
    )

    recovery = batch / (
        "recovery_" +
        datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    recovery.mkdir()

    save(
        recovery / "recovery_plan.json",
        {
            "original_results_sha256": original_sha,
            "valid_original_records": len(good),
            "missing_programs": len(missing),
            "missing_ids": sorted(missing),
            "original_markers": markers
        }
    )

    print(
        f"\n===== RECOVER {batch.name} =====",
        flush=True
    )

    print(
        f"Valid records preserved: {len(good)}"
    )

    print(
        f"Programs requiring retry: {len(missing)}"
    )

    retry_sha = None

    retry_markers = []

    if missing:

        retry = recovery / "retry"

        retry.mkdir()

        prepare_retry(
            batch, retry, missing
        )

        execute_vm(retry)

        if not verify(retry):

            raise RuntimeError(
                "Retry batch incomplete. "
                "Original and retry records preserved."
            )

        retrieved, remaining, retry_markers = (
            read_partial(retry)
        )

        assert not remaining

        assert set(retrieved) == missing

        assert set(good).isdisjoint(retrieved)

        retry_sha = file_sha(
            retry / "results.jsonl"
        )

        good.update(retrieved)

    manifest = load(batch / "batch.json")

    assert set(good) == set(
        manifest["programs"]
    )

    # Host-generated completion record is
    # explicitly identified as reconciliation,
    # not as a single uninterrupted guest run.

    finish = {
        "type": "finished",
        "completed": len(good),
        "origin": "host_reconciliation",
        "original_results_sha256": original_sha,
        "retry_results_sha256": retry_sha
    }

    finish["record_sha256"] = (
        record_checksum(finish)
    )

    merged = recovery / "merged"

    merged.mkdir()

    shutil.copy2(
        batch / "batch.json",
        merged / "batch.json"
    )

    with (
        merged / "results.jsonl"
    ).open("w") as f:

        for record in (
            [markers[0]]
            + list(good.values())
            + [finish]
        ):

            f.write(
                json.dumps(
                    record, sort_keys=True
                ) + "\n"
            )

    assert verify(merged)

    assert file_sha(
        batch / "results.jsonl"
    ) == original_sha

    # Preserve the original guest stream before
    # promoting the verified reconciled stream.

    original = recovery / "original_results.jsonl"

    shutil.copy2(
        batch / "results.jsonl",
        original
    )

    assert file_sha(original) == original_sha

    save(
        recovery / "recovery_summary.json",
        {
            "original_results_sha256": original_sha,
            "retry_results_sha256": retry_sha,
            "original_records_retained":
                len(good) - len(missing),
            "retried_programs": len(missing),
            "merged_programs": len(good),
            "retry_markers": retry_markers,
            "merged_results_sha256": file_sha(
                merged / "results.jsonl"
            ),
            "host_reconciled_completion": True
        }
    )

    temporary = (
        batch / "results.reconciled.tmp"
    )

    shutil.copy2(
        merged / "results.jsonl",
        temporary
    )

    os.replace(
        temporary,
        batch / "results.jsonl"
    )

    assert verify(batch)

    print(
        f"[PASS] {batch.name} recovered "
        f"without repeating valid records"
    )


def main():

    total = PREP["batches"]

    done = 0

    verified_programs = 0

    counts = Counter()

    for item in PREP["batch_inventory"]:

        batch = (
            ROOT / "batches"
            / f"batch_{item['batch']:03d}"
        )

        manifest = load(batch / "batch.json")

        assert manifest["jobs"] == item["jobs"]

        assert manifest["bundle_sha256"] == (
            item["bundle_sha256"]
        )

        print(
            f"\n===== {batch.name} =====",
            flush=True
        )

        if (
            batch / "results.jsonl"
        ).exists():

            if verify(batch):

                print(
                    "[PASS] Existing batch retained"
                )

            else:

                recover(batch)

        else:

            execute_vm(batch)

            if not verify(batch):

                recover(batch)

        verification = load(
            batch / "verification.json"
        )

        assert verification[
            "record_checksums_verified"
        ]

        assert verification[
            "verified_programs"
        ] == item["jobs"]

        assert verification["results_sha256"] == (
            file_sha(batch / "results.jsonl")
        )

        verified_programs += (
            verification["verified_programs"]
        )

        counts.update(
            verification["execution_statuses"]
        )

        done += 1

        save(
            ROOT / "execution_progress.json",
            {
                "verified_batches": done,
                "total_batches": total,
                "verified_programs": verified_programs,
                "scheduled_programs":
                    PREP["scheduled_programs"],
                "execution_statuses": dict(counts)
            }
        )

        print(
            f"Verified batches: {done}/{total} | "
            f"Programs: {verified_programs}/"
            f"{PREP['scheduled_programs']}",
            flush=True
        )

    assert done == total == 51

    assert verified_programs == (
        PREP["scheduled_programs"]
    ) == 60355

    assert sum(counts.values()) == verified_programs

    successful = counts["executed"]

    summary = {
        "verified_batches": done,
        "verified_programs": verified_programs,
        "execution_statuses": dict(counts),
        "total_development_pairs": 31145,
        "total_development_program_contexts": 62290,
        "successfully_executed": successful,
        "execution_coverage_all_contexts":
            successful / 62290,
        "execution_success_among_scheduled":
            successful / verified_programs,
        "runtime_unsupported_programs": 935,
        "missing_sample_programs": 1000,
        "sample_semantics_reviewed": False,
        "validation_scored": False,
        "test_evaluated": False
    }

    save(
        ROOT / "execution_summary.json",
        summary
    )

    print("\n===== FULL EXECUTION SUMMARY =====")

    print(json.dumps(summary, indent=2))

    print("[PASS] All 51 batches verified")
    print("[PASS] All 60,355 scheduled records verified")
    print("[PASS] Original execution observations retained")
    print("[PASS] No held-out test evaluation")


if __name__ == "__main__":
    main()
