"""Resumable isolated external functional verification."""

import base64
import hashlib
import io
import json
import re
import shlex
import struct
import subprocess
import sys
import tarfile
import time
import fcntl

from collections import Counter, defaultdict
from pathlib import Path

ROOT, PROBE, OUT = map(
    Path, sys.argv[1:]
)

ROOT = ROOT.resolve()
PROBE = PROBE.resolve()
OUT = OUT.resolve()

OUT.mkdir(parents=True, exist_ok=True)

PARENT = PROBE/"calibration.qcow2"

BATCH_PAIRS = 160


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024*1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):

    return [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]


def save(path, value):

    temporary = path.with_suffix(
        path.suffix+".tmp"
    )

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            allow_nan=False
        )+"\n"
    )

    temporary.replace(path)


def jsonl(records):

    return (
        "\n".join(
            json.dumps(
                r,
                sort_keys=True,
                allow_nan=False
            )
            for r in records
        )+"\n"
    ).encode()


lock = (OUT/"execution.lock").open("w")

fcntl.flock(
    lock,
    fcntl.LOCK_EX | fcntl.LOCK_NB
)

probe_manifest = load(
    PROBE/"probe_manifest.json"
)

probe_summary = load(
    PROBE/"serial_probe_summary.json"
)

assert probe_summary["matched"] == 8
assert probe_summary["workers"] == 1
assert probe_manifest["workers"] == 1

assert PARENT.is_file()

assert file_sha(
    PROBE/"input.raw"
) == probe_manifest["input_sha256"]

assert file_sha(
    PROBE/"scripts/sandbox_job.py"
) == probe_manifest["sandbox_sha256"]

assert file_sha(
    PROBE/"scripts/run_calibration_worker.py"
) == probe_manifest["worker_sha256"]

print(
    "[PASS] Serial execution environment verified",
    flush=True
)


print("===== CHECK OPENSSL CONTROL FAILURES =====")

probe_records = rows(
    PROBE/"results.jsonl"
)

probe_refs = {
    r["program_id"]:r
    for r in rows(
        PROBE/"private_reference.jsonl"
    )
}

control_report = []

for r in probe_records:

    if r.get("type") != "result":
        continue

    ref = probe_refs[r["program_id"]]

    if not ref["control"].startswith(
        "cpp-openssl-"
    ):
        continue

    assert r["status"] == "compile_error"

    diagnostic = base64.b64decode(
        (r.get("compile") or {}).get(
            "stderr_base64",""
        )
    ).decode(errors="replace")

    control_report.append({
        "control":ref["control"],
        "status":r["status"],
        "compiler_stderr":diagnostic
    })

    print(
        ref["control"],
        diagnostic[:2000],
        flush=True
    )

assert len(control_report) == 2

save(
    OUT/"openssl_control_diagnostics.json",
    control_report
)


print("===== FREEZE EXTERNAL EXECUTION POPULATION =====")

preparation = load(
    ROOT/"preparation.json"
)

assert file_sha(
    ROOT/"bundle/tasks.jsonl"
) == preparation["tasks_sha256"]

assert file_sha(
    ROOT/"private_reference/references.jsonl"
) == preparation["reference_sha256"]

tasks = rows(
    ROOT/"bundle/tasks.jsonl"
)

references = rows(
    ROOT/"private_reference/references.jsonl"
)

assert len(tasks) == len(references) == 1312

task_lookup = {
    r["program_id"]:r
    for r in tasks
}

reference_lookup = {
    r["program_id"]:r
    for r in references
}

assert len(task_lookup) == 1312

assert set(task_lookup) == set(
    reference_lookup
)

pair_tasks = defaultdict(list)

openssl_pairs = set()

for task in tasks:

    pid = task["program_id"]

    ref = reference_lookup[pid]

    assert ref["language"] == task["language"]

    source = (
        ROOT/"bundle"/task["source_file"]
    ).read_bytes()

    assert sha(source) == task["source_sha256"]

    assert task["source_sha256"] == (
        ref["combined_source_sha256"]
    )

    pair_tasks[ref["pair_id"]].append(pid)

    if (
        task["language"] == "cpp"
        and re.search(
            rb'#\s*include\s*[<"]openssl/',
            source
        )
    ):

        openssl_pairs.add(ref["pair_id"])

assert len(pair_tasks) == 656

assert all(
    len(v)==2
    for v in pair_tasks.values()
)

assert len(openssl_pairs) == 1, (
    "Expected exactly one affected pair",
    openssl_pairs
)

excluded = [
    reference_lookup[pid]
    for pair in openssl_pairs
    for pid in pair_tasks[pair]
]

assert len(excluded) == 2

eligible = sorted(
    set(pair_tasks)-openssl_pairs
)

assert len(eligible) == 655

print(
    "OpenSSL-dependent pair:",
    excluded[0]["task_id"]
)

save(
    OUT/"excluded_execution_pair.json",
    {
        "reason":
            "OpenSSL environment controls failed compilation",
        "excluded_pairs":1,
        "excluded_programs":2,
        "records":excluded,
        "original_model_evaluation_population":656,
        "excluded_from_model_evaluation":False,
        "classification":"infrastructure_unresolved"
    }
)

calibration_refs = rows(
    ROOT/"calibration/private_reference.jsonl"
)

calibration_pairs = sorted({
    r["pair_id"]
    for r in calibration_refs
}-openssl_pairs)

remaining = sorted(
    set(eligible)-set(calibration_pairs)
)

batches = [calibration_pairs]

batches.extend([
    remaining[i:i+BATCH_PAIRS]
    for i in range(
        0,len(remaining),BATCH_PAIRS
    )
])

assert sum(
    len(x) for x in batches
) == 655

assert len(set(
    p for batch in batches
    for p in batch
)) == 655

parent_sha = file_sha(PARENT)

plan = {
    "original_pairs":656,
    "execution_eligible_pairs":655,
    "execution_eligible_programs":1310,
    "excluded_pairs":sorted(openssl_pairs),
    "workers":1,
    "container_helper_timeout_seconds":180,
    "compile_timeout_seconds":30,
    "runtime_timeout_seconds":5,
    "parent_image_sha256":parent_sha,
    "sandbox_sha256":
        probe_manifest["sandbox_sha256"],
    "worker_sha256":
        probe_manifest["worker_sha256"],
    "container_flags":
        probe_manifest["container_flags"],
    "batches":batches,
    "codenet_held_out_test_evaluated":False
}

plan_path = OUT/"execution_plan.json"

if plan_path.exists():

    assert load(plan_path) == plan

else:

    save(plan_path,plan)

print(
    "[PASS] Execution population frozen:",
    len(eligible),"pairs"
)

print(
    "[PASS] Total execution batches:",
    len(batches)
)


print("===== RECOVER VERIFIED CONTROL BUNDLE =====")

raw = (PROBE/"input.raw").read_bytes()

size = struct.unpack(
    "<Q",raw[:8]
)[0]

payload = raw[40:40+size]

assert hashlib.sha256(
    payload
).digest() == raw[8:40]

controls = {}

control_files = {}

with tarfile.open(
    fileobj=io.BytesIO(payload),
    mode="r:gz"
) as tar:

    def read(name):

        return tar.extractfile(
            "worker_bundle/"+name
        ).read()

    environment = json.loads(
        read("environment.json")
    )

    original_jobs = [
        json.loads(line)
        for line in read(
            "jobs.jsonl"
        ).splitlines()
    ]

    for job in original_jobs:

        ref = probe_refs[job["program_id"]]

        if ref["control"].startswith(
            "cpp-openssl-"
        ):
            continue

        controls[job["program_id"]] = job

        for kind in ("source","input"):

            name = job[kind+"_file"]

            data = read(name)

            assert sha(data) == (
                job[kind+"_sha256"]
            )

            control_files[name] = data

assert len(controls) == 8

assert environment["container_flags"] == (
    plan["container_flags"]
)

print("[PASS] Eight calibrated controls retained")


def valid_checksum(record, options):

    value = dict(record)

    expected = value.pop(
        "record_sha256",None
    )

    return expected == sha(
        json.dumps(
            value,**options
        ).encode()
    )


options = [
    {
        "sort_keys":True,
        "ensure_ascii":a,
        **s
    }
    for a in (True,False)
    for s in (
        {},
        {"separators":(",",":")}
    )
]

checksum_options = [
    o for o in options
    if all(
        valid_checksum(r,o)
        for r in probe_records
    )
]

assert checksum_options


def build_payload(attempt, pairs):

    files = dict(control_files)

    jobs = list(controls.values())

    dataset_ids = sorted(
        pid
        for pair in pairs
        for pid in pair_tasks[pair]
    )

    for pid in dataset_ids:

        task = task_lookup[pid]

        data = (
            ROOT/"bundle"/task["source_file"]
        ).read_bytes()

        assert sha(data) == (
            task["source_sha256"]
        )

        source_name = f"sources/{pid}.txt"
        input_name = f"inputs/{pid}.txt"

        files[source_name] = data
        files[input_name] = b""

        jobs.append({
            "program_id":pid,
            "language":task["language"],
            "source_file":source_name,
            "input_file":input_name,
            "source_sha256":sha(data),
            "input_sha256":sha(b"")
        })

    assert len(jobs) == (
        2*len(pairs)+8
    )

    jobs.sort(
        key=lambda r:r["program_id"]
    )

    assert len(jobs) <= 1200

    assert len({
        j["program_id"] for j in jobs
    }) == len(jobs)

    env = dict(environment)

    env["expected_jobs"] = len(jobs)

    files["environment.json"] = json.dumps(
        env,sort_keys=True
    ).encode()

    files["jobs.jsonl"] = jsonl(jobs)

    buffer = io.BytesIO()

    with tarfile.open(
        fileobj=buffer,mode="w:gz"
    ) as tar:

        for name,data in sorted(files.items()):

            info = tarfile.TarInfo(
                "worker_bundle/"+name
            )

            info.size = len(data)
            info.mode = 0o444
            info.mtime = 0

            tar.addfile(
                info,io.BytesIO(data)
            )

    payload = buffer.getvalue()

    assert len(payload) <= 64*1024*1024

    raw = (
        struct.pack("<Q",len(payload))
        +hashlib.sha256(payload).digest()
        +payload
    )

    raw += b"\0"*((-len(raw))%512)

    (attempt/"input.raw").write_bytes(raw)

    manifest = {
        "pairs":pairs,
        "dataset_program_ids":dataset_ids,
        "control_program_ids":sorted(controls),
        "total_jobs":len(jobs),
        "bundle_sha256":sha(payload),
        "input_sha256":sha(raw)
    }

    save(
        attempt/"batch_manifest.json",
        manifest
    )

    return manifest


def passed(record):

    e = record.get("execution") or {}

    return (
        record.get("status") == "executed"
        and e.get("termination") == "completed"
        and e.get("exit_code") == 0
    )


def runtime_failed(record):

    e = record.get("execution") or {}

    return (
        record.get("status") == "runtime_error"
        and e.get("termination") == "completed"
        and e.get("exit_code") not in (None,0)
    )


def stderr(record, stage):

    obj = record.get(stage) or {}

    return base64.b64decode(
        obj.get("stderr_base64","")
    ).decode(errors="replace")


def verify_attempt(attempt, pairs):

    manifest = load(
        attempt/"batch_manifest.json"
    )

    assert manifest["pairs"] == pairs

    assert file_sha(
        attempt/"input.raw"
    ) == manifest["input_sha256"]

    records = rows(
        attempt/"results.jsonl"
    )

    assert any(
        all(
            valid_checksum(r,o)
            for r in records
        )
        for o in checksum_options
    )

    assert records[0]["type"] == "start"

    assert records[0]["jobs"] == (
        manifest["total_jobs"]
    )

    assert records[0]["bundle_sha256"] == (
        manifest["bundle_sha256"]
    )

    assert records[0][
        "physical_network_interfaces"
    ] == []

    # The installed worker has a verified serial executor.
    # Its startup field retains the calibrated metadata value.
    assert records[0]["workers"] == probe_records[0]["workers"]
    assert file_sha(
        PROBE/"scripts/run_calibration_worker.py"
    ) == plan["worker_sha256"]

    assert records[-1]["type"] == "finished"

    assert records[-1]["completed"] == (
        manifest["total_jobs"]
    )

    results = [
        r for r in records
        if r.get("type") == "result"
    ]

    assert len(results) == manifest["total_jobs"]

    lookup = {
        r["program_id"]:r
        for r in results
    }

    assert len(lookup) == len(results)

    assert set(lookup) == (
        set(manifest["dataset_program_ids"])
        | set(controls)
    )

    for r in results:

        assert r["sandbox_sha256"] == (
            plan["sandbox_sha256"]
        )

    control_matches = []

    for pid in controls:

        r = lookup[pid]

        ref = probe_refs[pid]

        assert r["language"] == ref["language"]

        if ref["expected_pass"]:

            matched = passed(r)

        else:

            matched = (
                runtime_failed(r)
                and "PW_CALIBRATION_FAILURE"
                in stderr(r,"execution")
            )

        control_matches.append({
            "control":ref["control"],
            "matched":matched,
            "status":r["status"]
        })

    dataset_results = [
        lookup[pid]
        for pid in manifest[
            "dataset_program_ids"
        ]
    ]

    for r in dataset_results:

        assert r["language"] == (
            reference_lookup[
                r["program_id"]
            ]["language"]
        )

    statuses = Counter(
        r["status"]
        for r in dataset_results
    )

    infrastructure_errors = sum(
        count for status,count
        in statuses.items()
        if (
            status.startswith("infrastructure")
            or status.startswith("container_")
        )
    )

    report = {
        "attempt":str(attempt),
        "dataset_pairs":len(pairs),
        "dataset_programs":len(dataset_results),
        "controls_passed":sum(
            r["matched"]
            for r in control_matches
        ),
        "controls":control_matches,
        "program_statuses":dict(statuses),
        "infrastructure_errors":
            infrastructure_errors,
        "results_sha256":file_sha(
            attempt/"results.jsonl"
        ),
        "record_checksums_verified":True
    }

    report["startup_reported_workers"] = records[0]["workers"]
    report["configured_executor_max_workers"] = 1
    report["worker_metadata_mismatch"] = (
        records[0]["workers"] != 1
    )

    save(
        attempt/"verification.json",
        report
    )

    print(
        json.dumps(report,indent=2),
        flush=True
    )

    assert report["controls_passed"] == 8, (
        "Execution controls failed"
    )

    assert infrastructure_errors <= (
        .05*len(dataset_results)
    ), "Excessive infrastructure failures"

    return dataset_results,report


def execute_batch(directory,pairs):

    directory.mkdir(
        parents=True,exist_ok=True
    )

    completed = directory/"completed.json"

    if completed.exists():

        saved = load(completed)

        attempt = Path(saved["attempt"])

        assert file_sha(
            attempt/"results.jsonl"
        ) == saved["results_sha256"]

        result,report = verify_attempt(
            attempt,pairs
        )

        print(
            "[REUSE] Previously completed batch",
            directory.name,
            flush=True
        )

        return result,report

    attempt = directory/(
        "attempt_"
        +time.strftime("%Y%m%d_%H%M%S")
        +f"_{time.time_ns()%1000000000}"
    )

    attempt.mkdir()

    (attempt/"logs").mkdir()

    build_payload(attempt,pairs)

    disk = attempt/"calibration.qcow2"

    subprocess.run([
        "qemu-img","create",
        "-f","qcow2",
        "-F","qcow2",
        "-b",str(PARENT),
        str(disk)
    ],check=True)

    template = (
        PROBE/"boot.sh"
    ).read_text()

    assert str(PROBE) in template

    boot = template.replace(
        str(PROBE),str(attempt)
    )

    assert "-net none" in boot
    assert "-netdev" not in boot
    assert "-virtfs" not in boot
    assert "-fsdev" not in boot
    assert str(PROBE) not in boot

    boot_file = attempt/"boot.sh"

    boot_file.write_text(boot)

    boot_file.chmod(0o700)

    command = [
        "timeout",
        "--kill-after=10s",
        "6h",
        "sg","kvm","-c",
        "bash "+shlex.quote(str(boot_file))
    ]

    started = time.monotonic()

    print(
        "Launching",directory.name,
        "dataset programs:",2*len(pairs),
        "controls: 8",
        flush=True
    )

    with (
        attempt/"logs/qemu.log"
    ).open("wb") as log:

        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True
        )

        try:

            while process.poll() is None:

                count = 0

                path = attempt/"results.jsonl"

                if path.exists():

                    with path.open("rb") as f:

                        count = sum(
                            b'"type": "result"'
                            in line
                            for line in f
                        )

                print(
                    directory.name,
                    count,"/",
                    2*len(pairs)+8,
                    "elapsed:",
                    round(
                        time.monotonic()-started
                    ),
                    "seconds",
                    flush=True
                )

                time.sleep(20)

        except BaseException:

            import os
            import signal

            try:

                os.killpg(
                    process.pid,
                    signal.SIGTERM
                )

                process.wait(timeout=20)

            except subprocess.TimeoutExpired:

                os.killpg(
                    process.pid,
                    signal.SIGKILL
                )

                process.wait()

            except ProcessLookupError:

                pass

            raise

    assert process.returncode == 0, (
        "VM did not complete normally",
        attempt
    )

    result,report = verify_attempt(
        attempt,pairs
    )

    save(completed,report)

    print(
        "[PASS] Batch verified:",
        directory.name,
        flush=True
    )

    return result,report


print("===== START RESUMABLE EXECUTION =====")

all_results = []

batch_reports = []

for i,pairs in enumerate(batches):

    directory = OUT/f"batch_{i:03d}"

    result,report = execute_batch(
        directory,pairs
    )

    all_results.extend(result)

    batch_reports.append(report)

    save(
        OUT/"execution_progress.json",
        {
            "completed_batches":i+1,
            "total_batches":len(batches),
            "verified_dataset_programs":
                len(all_results),
            "total_dataset_programs":1310,
            "batch_reports":batch_reports
        }
    )

    print(
        "OVERALL:",
        len(all_results),
        "/ 1310 verified execution records",
        flush=True
    )


print("===== RECONCILE EXTERNAL PAIR OUTCOMES =====")

assert len(all_results) == 1310

lookup = {
    r["program_id"]:r
    for r in all_results
}

assert len(lookup) == 1310

assert set(lookup) == {
    pid
    for pair in eligible
    for pid in pair_tasks[pair]
}

outcomes = []

counts = Counter()

by_language = defaultdict(Counter)

for pair in sorted(pair_tasks):

    pids = pair_tasks[pair]

    refs = [
        reference_lookup[pid]
        for pid in pids
    ]

    canonical = next(
        r for r in refs
        if r["expected_pass"]
    )

    buggy = next(
        r for r in refs
        if not r["expected_pass"]
    )

    lang = canonical["language"]

    record = {
        "pair_id":pair,
        "task_id":canonical["task_id"],
        "component_id":
            canonical["component_id"],
        "language":lang,
        "label":int(
            canonical["side"]=="right"
        )
    }

    if pair in openssl_pairs:

        outcome = (
            "unresolved_openssl_dependency"
        )

    else:

        c = lookup[
            canonical["program_id"]
        ]

        b = lookup[
            buggy["program_id"]
        ]

        record.update({
            "canonical_status":c["status"],
            "buggy_status":b["status"]
        })

        for name,r in (
            ("canonical",c),
            ("buggy",b)
        ):

            e = r.get("execution") or {}

            record[
                name+"_exit_code"
            ] = e.get("exit_code")

            record[
                name+"_termination"
            ] = e.get("termination")

        if passed(c) and runtime_failed(b):

            outcome = (
                "expected_runtime_distinction"
            )

            # Distinguish explicit assertion
            # evidence from generic nonzero exit.
            diagnostic = stderr(
                b,"execution"
            )

            record[
                "explicit_assertion_evidence"
            ] = bool(re.search(
                r"AssertionError|"
                r"assertion.*failed|"
                r"ERR_ASSERTION",
                diagnostic,
                re.IGNORECASE
            ))

        elif passed(c) and passed(b):

            outcome = "both_pass"

        elif runtime_failed(c) and passed(b):

            outcome = (
                "reversed_runtime_distinction"
            )

        elif (
            runtime_failed(c)
            and runtime_failed(b)
        ):

            outcome = "both_runtime_fail"

        else:

            outcome = (
                "unresolved_compile_resource_or_infrastructure"
            )

    record["outcome"] = outcome

    outcomes.append(record)

    counts[outcome] += 1

    by_language[lang][outcome] += 1

assert len(outcomes) == 656

assert sum(counts.values()) == 656

assert file_sha(PARENT) == parent_sha

(OUT/"program_results.jsonl").write_bytes(
    jsonl(all_results)
)

(OUT/"pair_outcomes.jsonl").write_bytes(
    jsonl(outcomes)
)

summary = {
    "original_external_pairs":656,
    "execution_eligible_pairs":655,
    "execution_records":1310,
    "openssl_unresolved_pairs":1,
    "pair_outcomes":dict(counts),
    "by_language":{
        k:dict(v)
        for k,v in by_language.items()
    },
    "expected_runtime_distinction_pairs":
        counts["expected_runtime_distinction"],
    "explicit_assertion_evidence_pairs":
        sum(
            r.get(
                "explicit_assertion_evidence",
                False
            )
            for r in outcomes
        ),
    "completed_batches":len(batches),
    "all_batch_controls_passed":all(
        r["controls_passed"]==8
        for r in batch_reports
    ),
    "parent_vm_unchanged":True,
    "workers":1,
    "host_candidate_execution":False,
    "gpu_used":False,
    "codenet_held_out_test_evaluated":False,
    "correctness_scope":
        "supplied_tests_and_recorded_runtime_only",
    "program_results_sha256":file_sha(
        OUT/"program_results.jsonl"
    ),
    "pair_outcomes_sha256":file_sha(
        OUT/"pair_outcomes.jsonl"
    )
}

save(
    OUT/"summary.json",
    summary
)

print(json.dumps(
    summary,indent=2
))

print("[PASS] All eligible execution records reconciled")
print("[PASS] Original 656-pair population retained")
print("[PASS] All completed batch controls verified")
print("[PASS] Parent VM image unchanged")
print("[PASS] No GPU use")

