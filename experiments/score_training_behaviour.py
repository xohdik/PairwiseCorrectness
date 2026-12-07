"""Training-only behavioural reconciliation and sample review."""
import os as _pairwise_os

import base64
import csv
import hashlib
import json
import re
import sys
import tarfile

from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path


FULL, OUT = map(Path, sys.argv[1:])

AUDIT = FULL.parent

SPEC = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/problem_descriptions')
)

FEASIBILITY = (
    AUDIT / "execution_feasibility_20261205_233307"
)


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


class SpecificationText(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0
        self.media = False

    def handle_starttag(self, tag, attrs):

        if tag in ("script", "style"):
            self.hidden += 1

        if tag in ("img", "object", "svg", "math"):
            self.media = True

        if tag in (
            "p", "div", "br", "pre", "li",
            "h1", "h2", "h3", "tr"
        ):
            self.parts.append("\n")

    def handle_endtag(self, tag):

        if tag in ("script", "style"):
            self.hidden = max(0, self.hidden - 1)

        if tag in ("p", "div", "pre", "li", "tr"):
            self.parts.append("\n")

    def handle_data(self, data):

        if not self.hidden:
            self.parts.append(data)

    def text(self):

        return re.sub(
            r"\n{3,}",
            "\n\n",
            "".join(self.parts)
        ).strip()


prep = load(FULL / "preparation.json")

execution = load(FULL / "execution_summary.json")

assert execution["verified_batches"] == 51

assert execution["verified_programs"] == 60355

assert execution["successfully_executed"] == 58926

reference_path = (
    FULL / "private_reference/references.jsonl"
)

assert file_sha(reference_path) == (
    prep["reference_sha256"]
)

refs = [
    json.loads(line)
    for line in reference_path.read_text().splitlines()
]

assert len(refs) == 31145

assert Counter(
    r["role"] for r in refs
) == {
    "train": 24895,
    "validation": 6250
}

training = [
    r for r in refs
    if r["role"] == "train"
]

training_ids = {
    p["program_id"]
    for r in training
    for p in r["programs"]
    if p["execution_eligible"]
}

expected_ids = {
    p["program_id"]
    for r in refs
    for p in r["programs"]
    if p["execution_eligible"]
}

assert len(expected_ids) == 60355

print("===== VERIFY EXECUTION RECORDS =====")

observations = {}

seen = set()

all_status = Counter()

for item in prep["batch_inventory"]:

    batch = (
        FULL / "batches"
        / f"batch_{item['batch']:03d}"
    )

    verification = load(
        batch / "verification.json"
    )

    manifest = load(batch / "batch.json")

    path = batch / "results.jsonl"

    assert file_sha(path) == (
        verification["results_sha256"]
    )

    assert verification["record_checksums_verified"]

    local = set()

    with path.open("rb") as f:

        for line in f:

            r = json.loads(line)

            checksum = r.pop("record_sha256")

            assert checksum == sha(
                json.dumps(
                    r,
                    sort_keys=True,
                    separators=(",", ":")
                ).encode()
            )

            if r["type"] != "result":
                continue

            pid = r["program_id"]

            assert pid in manifest["programs"]

            assert r["language"] == (
                manifest["programs"][pid]
            )

            assert pid not in seen

            seen.add(pid)
            local.add(pid)

            all_status[r["status"]] += 1

            # Retain training observations only.
            # Validation outputs are not scored.

            if pid in training_ids:
                observations[pid] = r

    assert local == set(manifest["programs"])

    if (item["batch"] + 1) % 10 == 0:

        print(
            f"Verified {item['batch'] + 1}/51 batches",
            flush=True
        )

assert seen == expected_ids

assert set(observations) == training_ids

assert dict(all_status) == (
    execution["execution_statuses"]
)

print("[PASS] All 60355 observation identities verified")
print("[PASS] Only training outputs selected for scoring")


def classify(a, b, accepted_side):

    if a is None or b is None:
        return "incomplete"

    if a and b:
        return "both_match"

    if not a and not b:
        return "neither_matches"

    preferred = "left" if a else "right"

    return (
        "agreement"
        if preferred == accepted_side
        else "contradiction"
    )


by_language = defaultdict(Counter)

by_verdict = defaultdict(Counter)

by_problem = defaultdict(Counter)

program_status = defaultdict(Counter)

exact_counts = Counter()

total = Counter()

expected_cache = {}

pair_path = OUT / "training_pair_results.jsonl"

print("===== TRAINING-ONLY PROVISIONAL COMPARISON =====")

with pair_path.open("w") as out:

    for ref in training:

        pid = ref["problem_id"]

        lang = ref["language"]

        expected = None

        if ref["sample_available"]:

            if pid not in expected_cache:

                data = (
                    FULL / "private_reference"
                    / ref["expected_file"]
                ).read_bytes()

                assert sha(data) == (
                    ref["expected_sha256"]
                )

                expected_cache[pid] = data

            expected = expected_cache[pid]

        accepted_side = next(
            p["side"]
            for p in ref["programs"]
            if p["verdict"] == "accepted"
        )

        assert int(
            accepted_side == "right"
        ) == ref["label"]

        row = {}

        for p in ref["programs"]:

            program_id = p["program_id"]

            state = p["runtime_policy"]

            exact = token = None

            if p["execution_eligible"]:

                r = observations[program_id]

                assert r["language"] == lang

                state = r["status"]

                if state == "executed":

                    e = r["execution"]

                    assert e["exit_code"] == 0

                    assert e["termination"] == "completed"

                    observed = base64.b64decode(
                        e["stdout_base64"],
                        validate=True
                    )

                    assert expected is not None

                    exact = observed == expected

                    token = (
                        observed.split()
                        == expected.split()
                    )

            program_status[lang][state] += 1

            by_verdict[p["verdict"]][
                state if token is None
                else "token_match" if token
                else "token_mismatch"
            ] += 1

            row[p["side"]] = {
                "program_id": program_id,
                "status": state,
                "exact_match": exact,
                "token_match": token
            }

        a = row["left"]
        b = row["right"]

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

        by_language[lang][token_result] += 1

        by_problem[pid][token_result] += 1

        total[token_result] += 1

        exact_counts[exact_result] += 1

        # Evidence prediction is constructed
        # without using the original verdict.

        prediction = None

        if (
            a["token_match"] is not None
            and b["token_match"] is not None
            and a["token_match"] != b["token_match"]
        ):

            prediction = int(b["token_match"])

        out.write(json.dumps({
            "pair_id": ref["pair_id"],
            "problem_id": pid,
            "component_id": ref["component_id"],
            "language": lang,
            "role": "train",
            "label": ref["label"],
            "outcomes": row,
            "provisional_execution_prediction": prediction,
            "token_comparison": token_result,
            "exact_comparison": exact_result
        }) + "\n")

assert sum(total.values()) == 24895

assert sum(
    sum(c.values())
    for c in program_status.values()
) == 49790

resolved = (
    total["agreement"] + total["contradiction"]
)

successful = sum(
    c["executed"]
    for c in program_status.values()
)

metrics = {
    "training_pairs": 24895,
    "training_program_contexts": 49790,
    "scheduled_training_contexts": len(training_ids),
    "successfully_executed": successful,
    "execution_coverage": successful / 49790,
    "candidate_discrimination_rate": resolved / 24895,
    "conditional_verdict_agreement":
        total["agreement"] / resolved
        if resolved else None,
    "correct_candidate_resolution_rate":
        total["agreement"] / 24895,
    "abstention_rate":
        (24895 - resolved) / 24895
}

print("\n===== TRAINING RESULTS BY LANGUAGE =====")

for lang, counts in sorted(by_language.items()):

    print(lang, dict(counts))

print("\n===== TRAINING OUTCOMES BY VERDICT =====")

for verdict, counts in sorted(by_verdict.items()):

    print(verdict, dict(counts))

print("\n===== EXACT OUTPUT COMPARISON =====")

print(dict(exact_counts))

print("\n===== TOKEN OUTPUT COMPARISON =====")

print(dict(total))

print("\n===== TRAINING METRICS =====")

print(json.dumps(metrics, indent=2))

save(
    OUT / "training_comparison.json",
    {
        "metrics": metrics,
        "token_comparison": dict(total),
        "exact_comparison": dict(exact_counts),
        "by_language": {
            k: dict(v)
            for k, v in by_language.items()
        },
        "by_verdict": {
            k: dict(v)
            for k, v in by_verdict.items()
        },
        "program_status": {
            k: dict(v)
            for k, v in program_status.items()
        },
        "sample_semantics_reviewed": False,
        "validation_scored": False,
        "test_evaluated": False
    }
)

# Keep outcome-based diagnostics separate from
# the label-blind sample-policy review package.

diagnostics = [
    {
        "problem_id": pid,
        "training_pairs": sum(c.values()),
        **dict(c)
    }
    for pid, c in by_problem.items()
]

diagnostics.sort(
    key=lambda r: (
        -r.get("contradiction", 0),
        -r.get("neither_matches", 0),
        r["problem_id"]
    )
)

save(
    OUT / "training_problem_diagnostics.json",
    diagnostics
)

print("\n===== PREPARE LABEL-BLIND SAMPLE REVIEW =====")

sample_inventory_path = (
    FEASIBILITY / "sample_inventory.json"
)

assert file_sha(sample_inventory_path) == (
    prep["sample_inventory_sha256"]
)

samples = load(sample_inventory_path)

problems = sorted({
    r["problem_id"]
    for r in refs
    if r["sample_available"]
})

assert len(problems) == 1772

review = OUT / "sample_policy_review"

review.mkdir()

patterns = {
    "floating_point": (
        r"absolute error|relative error|"
        r"floating.point|decimal places|"
        r"error tolerance|precision|"
        r"10\s*\^\s*-\d+"
    ),
    "multiple_valid_outputs": (
        r"any valid|any solution|"
        r"any one of|any order|"
        r"multiple solutions|"
        r"more than one solution|"
        r"output any|print any"
    ),
    "special_judge": (
        r"special judge|custom checker|"
        r"output checker"
    ),
    "interactive": (
        r"interactive problem|"
        r"interaction with|"
        r"flush your output"
    ),
    "format_sensitive": (
        r"exactly one space|"
        r"case.sensitive|"
        r"blank line|"
        r"leading zeros|"
        r"trailing spaces"
    )
}

flag_counts = Counter()

review_rows = []

for index, pid in enumerate(problems, 1):

    sample = samples[pid]

    directory = review / pid

    directory.mkdir()

    raw_input = Path(
        sample["input"]["path"]
    ).read_bytes()

    raw_expected = Path(
        sample["expected_output"]["path"]
    ).read_bytes()

    assert sha(raw_input) == (
        sample["input"]["sha256"]
    )

    assert sha(raw_expected) == (
        sample["expected_output"]["sha256"]
    )

    assert raw_expected == (
        FULL / "private_reference"
        / f"{pid}.expected.txt"
    ).read_bytes()

    (directory / "input.txt").write_bytes(raw_input)

    (directory / "expected.txt").write_bytes(
        raw_expected
    )

    source = SPEC / f"{pid}.html"

    flags = []
    evidence = {}

    description_sha = ""

    if source.is_file():

        raw = source.read_bytes()

        description_sha = sha(raw)

        parser = SpecificationText()

        parser.feed(
            raw.decode("utf-8", errors="replace")
        )

        parser.close()

        text = parser.text()

        if parser.media:
            flags.append("nontext_content")

        if not text.strip():
            flags.append("empty_specification")

        for name, pattern in patterns.items():

            matches = list(
                re.finditer(pattern, text, re.I)
            )

            if matches:

                flags.append(name)

                evidence[name] = [
                    text[
                        max(0, m.start() - 120):
                        min(len(text), m.end() + 120)
                    ]
                    for m in matches[:5]
                ]

    else:

        text = "[Original description unavailable]"

        flags.append("missing_specification")

    (directory / "description.txt").write_text(
        text, encoding="utf-8"
    )

    save(
        directory / "metadata.json",
        {
            "problem_id": pid,
            "original_description_path": str(source),
            "description_sha256": description_sha,
            "input_sha256": sha(raw_input),
            "expected_sha256": sha(raw_expected),
            "automatic_flags": flags,
            "flag_contexts": evidence,
            "review_status": "pending"
        }
    )

    flag_counts.update(flags)

    if not flags:
        flag_counts["no_keyword_flags"] += 1

    review_rows.append({
        "problem_id": pid,
        "automatic_flags": ";".join(flags),
        "sample_validity": "pending",
        "comparison_policy": "pending",
        "absolute_tolerance": "",
        "relative_tolerance": "",
        "evidence_reference": "",
        "review_notes": ""
    })

    if index % 250 == 0:

        print(
            f"Review problems prepared: "
            f"{index}/{len(problems)}",
            flush=True
        )

review_rows.sort(
    key=lambda r: (
        not bool(r["automatic_flags"]),
        r["problem_id"]
    )
)

with (
    review / "review_decisions.tsv"
).open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(review_rows[0]),
        delimiter="\t"
    )

    writer.writeheader()
    writer.writerows(review_rows)

save(
    review / "review_summary.json",
    {
        "problems": len(problems),
        "flag_counts": dict(flag_counts),
        "automatically_approved": 0,
        "pending_review": len(problems),
        "execution_outcomes_in_review_package": False,
        "submission_verdicts_in_review_package": False
    }
)

archive = OUT / "sample_policy_review.tar.gz"

with tarfile.open(archive, "w:gz") as tar:

    tar.add(
        review,
        arcname="sample_policy_review"
    )

print("\n===== SAMPLE POLICY INVENTORY =====")

print(json.dumps(dict(flag_counts), indent=2))

print("[PASS] Training population reconciled")
print("[PASS] All candidate problems included in review")
print("[PASS] Review package contains no execution outcomes")
print("[PASS] No additional dataset execution")
print("[PASS] No validation scoring")
print("[PASS] No held-out test evaluation")

print("Review package:", archive)
print("Review package SHA256:", file_sha(archive))
print("Output:", OUT)

