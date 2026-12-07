"""Audit normalized lexical overlap across experimental partitions."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pygments
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, Text, Error

LANGUAGES = (
    "c", "cpp", "java", "javascript", "python", "ruby"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def fingerprint(lexer, code):

    tokens = []
    reconstructed = []
    errors = 0

    for _, kind, value in lexer.get_tokens_unprocessed(code):

        reconstructed.append(value)

        if kind in Error:
            errors += 1

        if (
            kind in Comment
            and kind not in Comment.Preproc
            and kind not in Comment.PreprocFile
        ):
            continue

        if kind in Text and value.isspace():
            continue

        tokens.append((str(kind), value))

    complete = "".join(reconstructed) == code

    normalized = sha(json.dumps(
        tokens,
        ensure_ascii=False,
        separators=(",", ":")
    ).encode("utf-8"))

    return normalized, len(tokens), errors, complete


def self_test():

    lexer = get_lexer_by_name("c")

    def fp(code):
        h, n, e, complete = fingerprint(lexer, code)
        assert complete and n > 0 and e == 0
        return h

    assert fp("int x = 1; /* comment */") == fp("int x=1;")
    assert fp("int x=1;") != fp("int x=2;")

    assert fp("#define N 1\nint x=N;") != \
        fp("#define N 2\nint x=N;")

    py = get_lexer_by_name("python")

    assert fingerprint(py, 'x="a b"')[0] != \
        fingerprint(py, 'x="ab"')[0]

    for lang in LANGUAGES:
        get_lexer_by_name(lang)

    print("[PASS] Comment and whitespace normalization")
    print("[PASS] Literal and preprocessor preservation")
    print("[PASS] All six language lexers available")


def audit(pool, matched, splits, sources, output):

    ps = load(pool / "summary.json")
    ms = load(matched / "summary.json")
    ss = load(splits / "summary.json")

    pf = pool / "candidate_pool.jsonl"
    mf = matched / "matched_groups.jsonl"
    sf = splits / "problem_splits.jsonl"

    assert sha(pf.read_bytes()) == ps["candidate_pool_sha256"]

    assert ps["candidate_pool_sha256"] == \
        ms["candidate_pool_sha256"]

    assert sha(mf.read_bytes()) == \
        ms["file_hashes"]["matched_groups.jsonl"]

    assert sha(sf.read_bytes()) == ss["split_sha256"]

    assert sha((matched / "summary.json").read_bytes()) == \
        ss["matched_summary_sha256"]

    assert ss["exact_hash_split_pass"] is True

    groups = {}

    for r in rows(mf):

        key = (r["problem_id"], r["language"])

        assert key not in groups
        groups[key] = set(r["all_candidate_hashes"])

    plan = {}

    for r in rows(sf):

        pid = r["problem_id"]
        roles = tuple(r["roles"])

        assert pid not in plan
        assert len(roles) == 5
        assert roles.count("test") == 1
        assert set(roles) <= {
            "train", "validation", "test"
        }

        plan[pid] = roles

    assert set(plan) == {p for p, _ in groups}

    lexers = {
        lang: get_lexer_by_name(lang)
        for lang in LANGUAGES
    }

    output.mkdir(parents=True, exist_ok=False)

    cache = {}
    buckets = defaultdict(list)
    stats = Counter()
    language_stats = defaultdict(Counter)
    seen = set()

    with (output / "lexical_issues.jsonl").open("w") as issues:

        for r in rows(pf):

            pid = r["problem_id"]
            lang = r["language"]
            key = (pid, lang)

            if key not in groups:
                continue

            assert key not in seen
            seen.add(key)

            records = r["accepted"] + r["wrong_answer"]

            assert len(records) == 10

            assert {
                x["code_sha256"] for x in records
            } == groups[key]

            for x in records:

                source = sources / x["source_path"]
                raw = source.read_bytes()

                assert sha(raw) == x["raw_sha256"], source

                code = raw.decode("utf-8").strip()
                h = sha(code.encode("utf-8"))

                assert h == x["code_sha256"], source

                stats["verified_records"] += 1
                language_stats[lang]["verified_records"] += 1

                ck = (lang, h)

                if ck not in cache:
                    cache[ck] = fingerprint(
                        lexers[lang], code
                    )

                normalized, n, errors, complete = cache[ck]

                record = {
                    "problem_id": pid,
                    "language": lang,
                    "submission_id": x["submission_id"],
                    "source_sha256": h,
                    "status": x["status"],
                    "lexical_tokens": n,
                    "lexer_errors": errors,
                    "complete_lexing": complete
                }

                if not complete or errors or n == 0:

                    stats["lexical_review_records"] += 1

                    language_stats[lang][
                        "lexical_review_records"
                    ] += 1

                    issues.write(
                        json.dumps(record, sort_keys=True) + "\n"
                    )

                    continue

                buckets[(lang, normalized)].append(record)

                stats["fingerprinted_records"] += 1

                language_stats[lang][
                    "fingerprinted_records"
                ] += 1

            if len(seen) % 1000 == 0:
                print(
                    f"Audited {len(seen)}/{len(groups)} groups",
                    flush=True
                )

    assert seen == set(groups)
    assert stats["verified_records"] == 10 * len(groups)

    assert stats["verified_records"] == (
        stats["fingerprinted_records"]
        + stats["lexical_review_records"]
    )

    findings = Counter()
    crossing = Counter()
    affected = set()

    with (output / "normalized_overlap.jsonl").open("w") as out:

        for (lang, h), records in sorted(buckets.items()):

            distinct = {
                r["source_sha256"] for r in records
            }

            if len(distinct) < 2:
                continue

            problems = {
                r["problem_id"] for r in records
            }

            verdicts = {
                r["status"] for r in records
            }

            crossing_folds = [
                i for i in range(5)
                if len({plan[p][i] for p in problems}) > 1
            ]

            findings["normalized_overlap_clusters"] += 1
            findings["cross_problem_clusters"] += len(problems) > 1
            findings["mixed_verdict_clusters"] += len(verdicts) > 1

            if crossing_folds:

                findings["cross_partition_clusters"] += 1
                affected.update(problems)

                for i in crossing_folds:
                    crossing[i] += 1

            out.write(json.dumps({
                "language": lang,
                "normalized_sha256": h,
                "distinct_source_hashes": len(distinct),
                "problem_ids": sorted(problems),
                "mixed_verdict": len(verdicts) > 1,
                "crossing_folds": crossing_folds,
                "records": records
            }, sort_keys=True) + "\n")

    report = {
        "version": "1.0.0",
        "pygments_version": pygments.__version__,
        "candidate_pool_sha256": ps["candidate_pool_sha256"],
        "split_sha256": ss["split_sha256"],
        "audited_groups": len(seen),
        "audited_problems": len(plan),
        "unique_language_source_keys": len(cache),
        "statistics": dict(stats),
        "per_language": {
            k: dict(v)
            for k, v in sorted(language_stats.items())
        },
        "findings": {
            k: findings[k] for k in (
                "normalized_overlap_clusters",
                "cross_problem_clusters",
                "mixed_verdict_clusters",
                "cross_partition_clusters"
            )
        },
        "crossing_clusters_by_fold": {
            str(i): crossing[i] for i in range(5)
        },
        "affected_problems": len(affected),
        "output_hashes": {
            p.name: sha(p.read_bytes())
            for p in sorted(output.glob("*.jsonl"))
        },
        "policy": (
            "Same-language lexical fingerprints excluding "
            "ordinary comments and whitespace; identifiers, "
            "literals and preprocessor directives retained"
        ),
        "semantic_equivalence_established": False,
        "approximate_clone_search_completed": False,
        "status": "normalized_overlap_diagnostic"
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] Input checksums verified")
    print("[PASS] Retained source records reverified")
    print("[PASS] Group counts reconciled")
    print("[PASS] Normalized overlap diagnostic completed")
    print("[PENDING] Approximate clone search")


if __name__ == "__main__":

    p = argparse.ArgumentParser(description=__doc__)

    for name in (
        "pool", "matched", "splits", "sources", "output"
    ):
        p.add_argument("--" + name, type=Path)

    p.add_argument("--self-test", action="store_true")

    a = p.parse_args()

    if a.self_test:
        self_test()
    else:
        args = vars(a)
        args.pop("self_test")

        if any(v is None for v in args.values()):
            p.error("All input and output paths are required")

        audit(**args)
