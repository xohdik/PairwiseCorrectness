"""Audit exact-code overlap across selected CodeNet candidates."""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter, defaultdict


def audit(pool, output):

    summary = json.loads(
        (pool / "summary.json").read_text()
    )

    manifest = pool / "candidate_pool.jsonl"
    raw = manifest.read_bytes()

    if hashlib.sha256(raw).hexdigest() != \
            summary["candidate_pool_sha256"]:
        raise ValueError("Candidate manifest checksum mismatch")

    groups = set()
    complete = set()
    entities = defaultdict(list)
    selected = Counter()
    complete_by_language = Counter()

    for line in raw.splitlines():

        r = json.loads(line)
        key = (r["problem_id"], r["language"])

        if key in groups:
            raise ValueError(f"Repeated group: {key}")

        groups.add(key)

        if r["full_pool"]:
            complete.add(key)
            complete_by_language[key[1]] += 1

        records = r["accepted"] + r["wrong_answer"]

        hashes = [x["code_sha256"] for x in records]

        if len(hashes) != len(set(hashes)):
            raise ValueError(f"Within-group duplicate: {key}")

        for x in records:

            selected[x["status"]] += 1

            entities[x["code_sha256"]].append({
                "problem_id": key[0],
                "language": key[1],
                "submission_id": x["submission_id"],
                "status": x["status"]
            })

    overlap = Counter()
    conflict_groups = set()
    cross_problem_groups = set()

    output.mkdir(parents=True, exist_ok=False)

    with (output / "overlap_records.jsonl").open("w") as f:

        for h, records in sorted(entities.items()):

            if len(records) < 2:
                continue

            keys = {
                (r["problem_id"], r["language"])
                for r in records
            }

            problems = {r["problem_id"] for r in records}
            languages = {r["language"] for r in records}
            verdicts = {r["status"] for r in records}

            cross_problem = len(problems) > 1
            cross_language = len(languages) > 1
            conflict = len(verdicts) > 1

            overlap["repeated_hashes"] += 1
            overlap["cross_group_hashes"] += len(keys) > 1
            overlap["cross_problem_hashes"] += cross_problem
            overlap["cross_language_hashes"] += cross_language
            overlap["mixed_verdict_hashes"] += conflict

            if cross_problem:
                cross_problem_groups.update(keys)

            if conflict:
                conflict_groups.update(keys)

            f.write(json.dumps({
                "code_sha256": h,
                "cross_problem": cross_problem,
                "cross_language": cross_language,
                "mixed_verdict": conflict,
                "records": records
            }, sort_keys=True) + "\n")

    retained = complete - conflict_groups
    retained_by_language = Counter(
        lang for _, lang in retained
    )

    assert len(groups) == summary["group_count"]

    assert sum(complete_by_language.values()) == sum(
        x["full_pool_groups"]
        for x in summary["per_language"].values()
    )

    report = {
        "candidate_pool_sha256":
            summary["candidate_pool_sha256"],
        "groups": len(groups),
        "complete_groups": len(complete),
        "selected_by_verdict": dict(selected),
        "selected_records": sum(selected.values()),
        "unique_code_hashes": len(entities),
        "overlap": dict(overlap),
        "groups_with_cross_problem_overlap":
            len(cross_problem_groups),
        "groups_with_mixed_verdict_hashes":
            len(conflict_groups),
        "complete_groups_without_mixed_verdict_hashes":
            len(retained),
        "provisional_pairs_per_regime":
            5 * len(retained),
        "complete_by_language":
            dict(complete_by_language),
        "retained_by_language":
            dict(retained_by_language),
        "scope": "Selected candidate pool only",
        "status": "audited_not_training_ready"
    }

    (output / "mixed_verdict_groups.json").write_text(
        json.dumps(sorted(conflict_groups), indent=2)
    )

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps(report, indent=2))
    print("[PASS] Candidate checksum verified")
    print("[PASS] Group counts reconciled")
    print("[PASS] Exact-code overlap inventory generated")
    print("[PENDING] Token-length and specification eligibility")
    print("[PENDING] Final global split integrity")


if __name__ == "__main__":

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)

    audit(**vars(p.parse_args()))
