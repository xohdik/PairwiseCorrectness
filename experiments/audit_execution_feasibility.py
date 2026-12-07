"""Development-only sample I/O and execution feasibility audit."""
import os as _pairwise_os

import argparse
import hashlib
import json
import os
import shutil
import subprocess

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import natural_split_pilot as natural
import controlled_leakage_pilot as base

AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

SAMPLES = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/derived/input_output/data')
)

LANGUAGES = (
    "python", "cpp", "java",
    "c", "ruby", "javascript"
)

RUNTIMES = {
    "python": ["python3", "pypy3"],
    "cpp": ["g++", "clang++"],
    "java": ["java", "javac"],
    "c": ["gcc", "clang"],
    "ruby": ["ruby"],
    "javascript": ["node"]
}

ISOLATION = [
    "bwrap", "nsjail", "firejail",
    "docker", "podman", "unshare",
    "systemd-run", "timeout", "prlimit"
]


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def save(path, obj):

    path.write_text(
        json.dumps(
            obj, indent=2, sort_keys=True
        ) + "\n",
        encoding="utf-8"
    )


def version(command):

    path = shutil.which(command)

    if path is None:

        return {
            "available": False
        }

    flag = "-version" if command in (
        "java", "javac"
    ) else "--version"

    try:

        result = subprocess.run(
            [path, flag],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
            check=False
        )

        message = (
            result.stdout + "\n"
            + result.stderr
        ).strip()

        return {
            "available": True,
            "path": path,
            "returncode": result.returncode,
            "version": message[:1000]
        }

    except Exception as exc:

        return {
            "available": True,
            "path": path,
            "version_error": str(exc)
        }


def sample_file(path):

    if not path.is_file():

        return {
            "present": False
        }

    size = path.stat().st_size

    data = path.read_bytes()

    assert len(data) == size

    try:

        text = data.decode("utf-8")
        utf8 = True

    except UnicodeDecodeError:

        text = None
        utf8 = False

    return {
        "present": True,
        "path": str(path),
        "bytes": size,
        "sha256": hashlib.sha256(data).hexdigest(),
        "valid_utf8": utf8,
        "contains_nul": b"\x00" in data,
        "empty": size == 0,
        "lines": len(data.splitlines()),
        "whitespace_tokens": (
            len(text.split())
            if utf8 else None
        )
    }


def sample_status(inp, out):

    if not inp["present"]:

        return "missing_input"

    if not out["present"]:

        return "missing_expected_output"

    if (
        not inp["valid_utf8"]
        or not out["valid_utf8"]
        or inp["contains_nul"]
        or out["contains_nul"]
    ):

        return "nontext_sample"

    # An empty input can be legitimate.
    # An empty expected output requires review.
    if out["empty"]:

        return "empty_output_review"

    return "candidate_available"


def describe(values):

    if not values:

        return None

    x = np.asarray(values, dtype=float)

    return {
        "minimum": float(x.min()),
        "median": float(np.median(x)),
        "p90": float(np.quantile(x, .90)),
        "p99": float(np.quantile(x, .99)),
        "maximum": float(x.max())
    }


def run(output):

    assert SAMPLES.is_dir(), SAMPLES

    output.mkdir(
        parents=True, exist_ok=False
    )

    populations = natural.load_all()

    sources, roles = base.load_source_inventory()

    primary = populations[1]

    assert len(primary) == 31145

    assert all(
        r["fold_roles"][0] in (
            "train", "validation"
        )
        for r in primary
    )

    problems = sorted({
        r["problem_id"]
        for r in primary
    })

    print(
        "Development problems:",
        len(problems)
    )

    samples = {}

    status_counts = Counter()

    for pid in problems:

        assert Path(pid).name == pid

        directory = SAMPLES / pid

        inp = sample_file(
            directory / "input.txt"
        )

        out = sample_file(
            directory / "output.txt"
        )

        status = sample_status(inp, out)

        samples[pid] = {
            "problem_id": pid,
            "status": status,
            "input": inp,
            "expected_output": out
        }

        status_counts[status] += 1

    save(
        output / "sample_inventory.json",
        samples
    )

    print("\n===== PROBLEM-LEVEL SAMPLE COVERAGE =====")

    for status, count in sorted(
        status_counts.items()
    ):

        print(
            f"{status:25s} "
            f"{count:5d} "
            f"({count/len(problems):.2%})"
        )

    pair_coverage = []

    for k in natural.REUSE:

        counts = defaultdict(Counter)

        for r in populations[k]:

            assert r["problem_id"] in samples

            role = r["fold_roles"][0]

            assert role in (
                "train", "validation"
            )

            for side in ("left", "right"):

                digest = r[side + "_sha256"]

                assert digest in sources
                assert roles[digest] == role

            key = (
                r["language"], role
            )

            s = counts[key]

            s["pairs"] += 1

            status = samples[
                r["problem_id"]
            ]["status"]

            s[status] += 1

        assert sum(
            s["pairs"]
            for s in counts.values()
        ) == 31145

        for (language, role), s in sorted(
            counts.items()
        ):

            pair_coverage.append({
                "reuse_limit": k,
                "language": language,
                "role": role,
                **dict(s),
                "candidate_fraction": (
                    s["candidate_available"]
                    / s["pairs"]
                )
            })

    print("\n===== SAMPLE COVERAGE: k=1 =====")

    for r in pair_coverage:

        if r["reuse_limit"] != 1:

            continue

        print(
            f"{r['language']:12s} "
            f"{r['role']:10s} "
            f"candidate="
            f"{r.get('candidate_available', 0)}"
            f"/{r['pairs']} "
            f"fraction="
            f"{r['candidate_fraction']:.4f}"
        )

    # Create a label-blind development execution
    # inventory with one entry per unique program
    # and problem context.

    documents = {}

    for r in primary:

        pid = r["problem_id"]

        role = r["fold_roles"][0]

        for side in ("left", "right"):

            digest = r[side + "_sha256"]

            key = (
                pid,
                r["language"],
                digest
            )

            record = {
                "problem_id": pid,
                "language": r["language"],
                "source_sha256": digest,
                "role": role,
                "sample_status":
                    samples[pid]["status"]
            }

            assert documents.setdefault(
                key, record
            ) == record

    execution_path = (
        output / "execution_inventory.jsonl"
    )

    doc_counts = Counter()

    with execution_path.open(
        "w", encoding="utf-8"
    ) as f:

        for key in sorted(documents):

            r = documents[key]

            f.write(
                json.dumps(
                    r, sort_keys=True
                ) + "\n"
            )

            doc_counts[
                r["sample_status"]
            ] += 1

    print("\n===== EXECUTION INVENTORY =====")

    print(
        "Unique program/problem contexts:",
        len(documents)
    )

    print(
        "Candidate contexts:",
        doc_counts["candidate_available"]
    )

    print(
        "No programs executed"
    )

    eligible_samples = [
        s for s in samples.values()
        if s["status"] == "candidate_available"
    ]

    sample_sizes = {
        "input_bytes": describe([
            s["input"]["bytes"]
            for s in eligible_samples
        ]),
        "expected_output_bytes": describe([
            s["expected_output"]["bytes"]
            for s in eligible_samples
        ])
    }

    runtime_report = {
        language: {
            command: version(command)
            for command in commands
        }
        for language, commands
        in RUNTIMES.items()
    }

    print("\n===== RUNTIME TOOLCHAINS =====")

    for language, commands in runtime_report.items():

        for command, report in commands.items():

            print(
                f"{language:12s} "
                f"{command:10s} "
                f"available={report['available']}"
            )

            if report.get("version"):

                print(
                    " ",
                    report["version"].splitlines()[0]
                )

    isolation = {
        command: {
            "available":
                shutil.which(command) is not None,
            "path":
                shutil.which(command)
        }
        for command in ISOLATION
    }

    print("\n===== ISOLATION TOOL INVENTORY =====")

    for command, info in isolation.items():

        print(
            f"{command:15s} "
            f"available={info['available']}"
        )

    environment = {
        "uid": os.getuid(),
        "gid": os.getgid(),
        "cpu_count": os.cpu_count(),
        "cgroup_v2_present": Path(
            "/sys/fs/cgroup/cgroup.controllers"
        ).is_file(),
        "user_namespace_limit": None
    }

    namespace_limit = Path(
        "/proc/sys/user/max_user_namespaces"
    )

    if namespace_limit.is_file():

        environment["user_namespace_limit"] = (
            namespace_limit.read_text().strip()
        )

    summary = {
        "purpose":
            "development_execution_feasibility",
        "development_pairs_per_regime": 31145,
        "development_problems": len(problems),
        "sample_root": str(SAMPLES),
        "problem_sample_status":
            dict(status_counts),
        "pair_coverage": pair_coverage,
        "sample_sizes": sample_sizes,
        "unique_program_problem_contexts":
            len(documents),
        "execution_candidate_contexts":
            doc_counts["candidate_available"],
        "execution_context_status":
            dict(doc_counts),
        "runtime_toolchains": runtime_report,
        "isolation_tool_inventory": isolation,
        "environment": environment,
        "sample_inventory_sha256":
            sha(output / "sample_inventory.json"),
        "execution_inventory_sha256":
            sha(execution_path),
        "sample_semantics_verified": False,
        "sandbox_security_verified": False,
        "dataset_programs_executed": 0,
        "test_evaluated": False
    }

    save(
        output / "summary.json",
        summary
    )

    assert len(pair_coverage) == 48

    print("\n[PASS] Development sample inventory created")
    print("[PASS] Input/output fingerprints recorded")
    print("[PASS] All 48 pair-coverage strata reconciled")
    print("[PASS] Label-blind execution inventory created")
    print("[PASS] Runtime toolchains audited")
    print("[PASS] Isolation tools inventoried")
    print("[PASS] No dataset programs executed")
    print("[PASS] No held-out test evaluation")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output",
        type=Path,
        required=True
    )

    run(p.parse_args().output)
