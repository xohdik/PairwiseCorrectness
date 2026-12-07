"""Audit full source and specification token lengths."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def token_lengths(tokenizer, texts):
    if not texts:
        return []

    encoded = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        verbose=False
    )

    return [len(ids) for ids in encoded["input_ids"]]


def specification_status(record):

    if record["status"] != "candidate_text":
        return "missing_or_unusable"

    flags = set(record["flags"])

    if any(f.startswith("nontext_") for f in flags):
        return "media_review"

    if "math_unbalanced_review" in flags:
        return "markup_review"

    if flags - {"math_sup", "math_sub"}:
        return "other_review"

    return "text_candidate"


def audit(pool, overlap, specifications, quality,
          sources, output, tokenizer_name):

    from transformers import AutoTokenizer

    ps = read_json(pool / "summary.json")
    os = read_json(overlap / "summary.json")
    qs = read_json(quality / "summary.json")

    pool_file = pool / "candidate_pool.jsonl"
    spec_file = specifications / "specifications.jsonl"

    pool_hash = sha(pool_file.read_bytes())
    spec_hash = sha(spec_file.read_bytes())

    assert pool_hash == ps["candidate_pool_sha256"]
    assert pool_hash == os["candidate_pool_sha256"]
    assert spec_hash == qs["inventory_sha256"]

    excluded = {
        tuple(x) for x in read_json(
            overlap / "mixed_verdict_groups.json"
        )
    }

    assert len(excluded) == \
        os["groups_with_mixed_verdict_hashes"]

    print("Loading tokenizer from local cache...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        local_files_only=True,
        use_fast=True
    )

    if not tokenizer.is_fast:
        raise ValueError("Fast tokenizer required")

    tokenizer_hash = sha(
        tokenizer.backend_tokenizer.to_str().encode("utf-8")
    )

    specs = {}
    spec_lengths = {}

    for r in read_jsonl(spec_file):

        pid = r["problem_id"]

        if pid in specs:
            raise ValueError(f"Repeated specification: {pid}")

        specs[pid] = r

        if r["status"] == "candidate_text":

            text = r["text"]

            assert sha(text.encode("utf-8")) == \
                r["text_sha256"], pid

            spec_lengths[pid] = token_lengths(
                tokenizer, [text]
            )[0]

    assert len(specs) == 3707

    output.mkdir(parents=True, exist_ok=False)

    stats = defaultdict(Counter)
    length_cache = {}
    groups = set()
    verified_records = 0

    with (output / "eligibility.jsonl").open(
        "w", encoding="utf-8"
    ) as out:

        for i, r in enumerate(read_jsonl(pool_file), 1):

            pid = r["problem_id"]
            lang = r["language"]
            key = (pid, lang)

            assert key not in groups
            groups.add(key)

            records = r["accepted"] + r["wrong_answer"]

            pending = {}
            for x in records:

                source = sources / x["source_path"]

                raw = source.read_bytes()

                assert sha(raw) == x["raw_sha256"], source

                code = raw.decode("utf-8").strip()
                h = sha(code.encode("utf-8"))

                assert h == x["code_sha256"], source

                verified_records += 1

                if h not in length_cache:
                    pending[h] = code

            hashes = list(pending)

            lengths = token_lengths(
                tokenizer, [pending[h] for h in hashes]
            )

            length_cache.update(zip(hashes, lengths))

            details = [
                {
                    "submission_id": x["submission_id"],
                    "code_sha256": x["code_sha256"],
                    "status": x["status"],
                    "tokens_with_specials":
                        length_cache[x["code_sha256"]]
                }
                for x in records
            ]

            lengths = [
                x["tokens_with_specials"] for x in details
            ]

            complete = r["full_pool"]
            nonmixed = key not in excluded

            code510 = complete and all(
                n <= 510 for n in lengths
            )

            code512 = complete and all(
                n <= 512 for n in lengths
            )

            spec = specs[pid]
            spec_status = specification_status(spec)
            spec_tokens = spec_lengths.get(pid)

            text_candidate = spec_status == "text_candidate"

            matched512 = (
                complete and nonmixed and code512
                and text_candidate
            )

            separate_encoder512 = (
                matched512
                and spec_tokens is not None
                and spec_tokens <= 512
            )

            s = stats[lang]

            s["groups"] += 1
            s["selected_submissions"] += len(records)
            s["submissions_over_510"] += sum(
                n > 510 for n in lengths
            )
            s["submissions_over_512"] += sum(
                n > 512 for n in lengths
            )
            s["complete_groups"] += complete
            s["complete_nonmixed"] += complete and nonmixed

            s["complete_nonmixed_code510"] += (
                nonmixed and code510
            )
            s["complete_nonmixed_code512"] += (
                nonmixed and code512
            )

            if complete and nonmixed:
                s["spec_" + spec_status] += 1

            s["matched_code512_text_candidate"] += matched512

            s["matched_separate_encoder512"] += (
                separate_encoder512
            )

            out.write(json.dumps({
                "problem_id": pid,
                "language": lang,
                "complete": complete,
                "mixed_verdict_group": not nonmixed,
                "code510": code510,
                "code512": code512,
                "specification_status": spec_status,
                "specification_tokens": spec_tokens,
                "specification_flags": spec["flags"],
                "matched_code512_text_candidate": matched512,
                "matched_separate_encoder512":
                    separate_encoder512,
                "submissions": details
            }, sort_keys=True) + "\n")

            if i % 1000 == 0:
                print(
                    f"Audited {i}/{ps['group_count']} groups",
                    flush=True
                )

    totals = Counter()

    for s in stats.values():
        totals.update(s)

    assert len(groups) == ps["group_count"]
    assert verified_records == os["selected_records"]
    assert len(length_cache) == os["unique_code_hashes"]

    assert totals["complete_groups"] == \
        os["complete_groups"]

    assert totals["complete_nonmixed"] == \
        os["complete_groups_without_mixed_verdict_hashes"]

    assert (
        totals["matched_separate_encoder512"]
        <= totals["matched_code512_text_candidate"]
        <= totals["complete_nonmixed_code512"]
        <= totals["complete_nonmixed"]
    )

    report = {
        "candidate_pool_sha256": pool_hash,
        "specification_inventory_sha256": spec_hash,
        "overlap_summary_sha256": sha(
            (overlap / "summary.json").read_bytes()
        ),
        "tokenizer": tokenizer_name,
        "tokenizer_sha256": tokenizer_hash,
        "tokenizer_model_max_length":
            tokenizer.model_max_length,
        "tokenizer_special_tokens":
            tokenizer.special_tokens_map,
        "verified_source_records": verified_records,
        "unique_tokenized_sources": len(length_cache),
        "tokenized_specifications": len(spec_lengths),
        "per_language": {
            k: dict(v) for k, v in sorted(stats.items())
        },
        "totals": dict(totals),
        "eligibility_sha256": sha(
            (output / "eligibility.jsonl").read_bytes()
        ),
        "policy": (
            "Full token lengths including special tokens; "
            "no truncation; text-only specification candidates "
            "remain semantically uncertified"
        ),
        "status": "eligibility_audit_complete"
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] Input inventory checksums verified")
    print("[PASS] Selected source hashes reverified")
    print("[PASS] Full untruncated token lengths measured")
    print("[PASS] Candidate and overlap counts reconciled")
    print("[PASS] Specification eligibility classified")
    print("[PENDING] Final cohort selection")
    print("[PENDING] Semantic specification validation")


if __name__ == "__main__":

    p = argparse.ArgumentParser(description=__doc__)

    for name in (
        "pool", "overlap", "specifications",
        "quality", "sources", "output"
    ):
        p.add_argument(
            "--" + name, type=Path, required=True
        )

    p.add_argument(
        "--tokenizer-name",
        default="microsoft/graphcodebert-base"
    )

    audit(**vars(p.parse_args()))
