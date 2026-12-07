"""Construct matched reuse-limit cohorts from audited candidates."""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

REGIMES = (1, 2, 3, 5)
BUDGETS = (512, 1024, 2048, 4096, 8192, 16384)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode("utf-8"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_record(handle, record):
    handle.write(
        json.dumps(record, sort_keys=True) + "\n"
    )


def make_pairs(group, reuse, seed, rotation=0):

    ac = group["accepted"]
    wa = group["wrong_answer"]

    assert len(ac) == len(wa) == 5
    assert reuse in REGIMES
    assert 0 <= rotation < 5

    pid = group["problem_id"]
    lang = group["language"]

    result = []

    for slot in range(5):

        a = ac[(slot // reuse + rotation) % 5]
        w = wa[slot]

        orientation = int(
            digest([seed, pid, lang, slot]), 16
        ) % 2

        left, right = (a, w) if orientation == 0 else (w, a)

        result.append({
            "pair_id": digest([
                pid, lang,
                a["submission_id"],
                w["submission_id"]
            ]),
            "problem_id": pid,
            "language": lang,
            "slot": slot,
            "reuse_limit": reuse,
            "assignment_rotation": rotation,
            "label": orientation,
            "accepted_id": a["submission_id"],
            "wrong_answer_id": w["submission_id"],
            "left_id": left["submission_id"],
            "right_id": right["submission_id"],
            "left_sha256": left["code_sha256"],
            "right_sha256": right["code_sha256"],
            "left_source": left["source_path"],
            "right_source": right["source_path"]
        })

    counts = Counter(
        r["accepted_id"] for r in result
    )

    assert max(counts.values()) <= reuse
    assert len(counts) == math.ceil(5 / reuse)
    assert len({r["wrong_answer_id"] for r in result}) == 5
    assert len({r["pair_id"] for r in result}) == 5

    return result


def build(pool, eligibility, output, seed, rotation):

    ps = read_json(pool / "summary.json")
    es = read_json(eligibility / "summary.json")

    pf = pool / "candidate_pool.jsonl"
    ef = eligibility / "eligibility.jsonl"

    ph = sha(pf.read_bytes())
    eh = sha(ef.read_bytes())

    assert ph == ps["candidate_pool_sha256"]
    assert ph == es["candidate_pool_sha256"]
    assert eh == es["eligibility_sha256"]

    eligible = {}

    for r in read_jsonl(ef):
        key = (r["problem_id"], r["language"])
        assert key not in eligible
        eligible[key] = r

    assert len(eligible) == ps["group_count"]

    output.mkdir(parents=True, exist_ok=False)

    totals = Counter()
    per_language = defaultdict(Counter)
    budgets = Counter()
    budget_by_language = defaultdict(Counter)
    labels = defaultdict(Counter)
    seen = set()
    group_lengths = []

    with ExitStack() as stack:

        files = {
            k: stack.enter_context(
                (output / f"pairs_k{k}.jsonl").open(
                    "w", encoding="utf-8"
                )
            )
            for k in REGIMES
        }

        gf = stack.enter_context(
            (output / "matched_groups.jsonl").open(
                "w", encoding="utf-8"
            )
        )

        for g in read_jsonl(pf):

            pid = g["problem_id"]
            lang = g["language"]
            key = (pid, lang)

            assert key not in seen
            seen.add(key)

            e = eligible[key]

            assert g["full_pool"] == e["complete"]

            records = g["accepted"] + g["wrong_answer"]

            source_map = {
                x["submission_id"]: (
                    x["code_sha256"], x["status"]
                )
                for x in records
            }

            audit_map = {
                x["submission_id"]: (
                    x["code_sha256"], x["status"]
                )
                for x in e["submissions"]
            }

            assert source_map == audit_map, key

            if not g["full_pool"]:
                totals["excluded_incomplete"] += 1
                continue

            if e["mixed_verdict_group"]:
                totals["excluded_mixed_verdict"] += 1
                continue

            lengths = {
                x["submission_id"]: x["tokens_with_specials"]
                for x in e["submissions"]
            }

            max_code = max(lengths.values())
            spec_tokens = e["specification_tokens"]

            text = (
                e["specification_status"] == "text_candidate"
            )

            cohorts = ["A_all_complete"]

            if text:
                cohorts.append("B_text_candidate")

            if text and max_code <= 512:
                cohorts.append("C_code512")

            if (
                text and max_code <= 512
                and spec_tokens is not None
                and spec_tokens <= 512
            ):
                cohorts.append("D_code_spec512")

            for cohort in cohorts:
                totals[cohort] += 1
                per_language[lang][cohort] += 1

            if text:

                assert spec_tokens is not None

                maximum = max(max_code, spec_tokens)
                group_lengths.append(maximum)

                for budget in BUDGETS:
                    if maximum <= budget:
                        budgets[str(budget)] += 1
                        budget_by_language[lang][str(budget)] += 1

            write_record(gf, {
                "problem_id": pid,
                "language": lang,
                "cohorts": cohorts,
                "max_code_tokens": max_code,
                "specification_tokens": spec_tokens,
                "specification_status": e["specification_status"],
                "specification_flags": e["specification_flags"],
                "semantic_validation": "pending",
                "all_candidate_hashes": sorted(
                    x["code_sha256"] for x in records
                )
            })

            reference = None

            for k in REGIMES:

                pairs = make_pairs(g, k, seed, rotation)

                match = [
                    (p["wrong_answer_id"], p["label"])
                    for p in pairs
                ]

                if reference is None:
                    reference = match
                else:
                    assert match == reference, key

                for p in pairs:

                    p["cohorts"] = cohorts
                    p["left_tokens"] = lengths[p["left_id"]]
                    p["right_tokens"] = lengths[p["right_id"]]

                    write_record(files[k], p)
                    labels[k][p["label"]] += 1

                totals[f"pairs_k{k}"] += len(pairs)

    assert seen == set(eligible)

    expected = es["totals"]

    mapping = {
        "A_all_complete": "complete_nonmixed",
        "B_text_candidate": "spec_text_candidate",
        "C_code512": "matched_code512_text_candidate",
        "D_code_spec512": "matched_separate_encoder512"
    }

    for cohort, original in mapping.items():
        assert totals[cohort] == expected[original], cohort

    for k in REGIMES:
        assert totals[f"pairs_k{k}"] == \
            5 * totals["A_all_complete"]

        assert labels[k] == labels[1]

    assert budgets["512"] == totals["D_code_spec512"]

    group_lengths.sort()

    quantiles = {
        str(q): group_lengths[
            math.ceil(q * len(group_lengths)) - 1
        ]
        for q in (0.50, 0.90, 0.95, 0.99, 1.0)
    } if group_lengths else {}

    report = {
        "version": "1.0.0",
        "sampling_seed": seed,
        "assignment_rotation": rotation,
        "candidate_pool_sha256": ph,
        "eligibility_sha256": eh,
        "group_counts": dict(totals),
        "per_language": {
            k: dict(v) for k, v in sorted(per_language.items())
        },
        "text_cohort_groups_by_token_budget": {
            str(k): budgets[str(k)] for k in BUDGETS
        },
        "token_budget_by_language": {
            k: dict(v) for k, v in sorted(
                budget_by_language.items()
            )
        },
        "text_cohort_max_input_token_quantiles": quantiles,
        "label_counts": {
            str(k): dict(v) for k, v in labels.items()
        },
        "file_hashes": {
            p.name: sha(p.read_bytes())
            for p in sorted(output.glob("*.jsonl"))
        },
        "status": "provisional_matched_pairs",
        "training_ready": False
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] Candidate and eligibility hashes verified")
    print("[PASS] All four cohort counts reconciled")
    print("[PASS] Identical WA candidates across regimes")
    print("[PASS] Identical pair orientation across regimes")
    print("[PASS] Accepted-program reuse limits enforced")
    print("[PASS] Token-budget sensitivity inventory generated")
    print("[PENDING] Semantic eligibility and final split integrity")


if __name__ == "__main__":

    p = argparse.ArgumentParser(description=__doc__)

    for name in ("pool", "eligibility", "output"):
        p.add_argument(
            "--" + name, type=Path, required=True
        )

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rotation", type=int,
                   choices=range(5), default=0)

    build(**vars(p.parse_args()))
