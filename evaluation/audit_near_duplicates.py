"""Deterministic same-language token-shingle overlap audit."""

import argparse
import hashlib
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import pygments
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, Text, Error


LANGUAGES = (
    "c", "cpp", "java",
    "javascript", "python", "ruby"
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


def lexical_tokens(lexer, code, vocabulary):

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

        token = (str(kind), value)

        tokens.append(
            vocabulary.setdefault(token, len(vocabulary))
        )

    if "".join(reconstructed) != code:
        return None

    if errors or not tokens:
        return None

    return tokens


def shingles(tokens, width=5):

    if len(tokens) <= width:
        return {tuple(tokens)}

    return {
        tuple(tokens[i:i + width])
        for i in range(len(tokens) - width + 1)
    }


def similar_pairs(sets, numerator=4, denominator=5):

    frequency = Counter(
        x for s in sets for x in s
    )

    postings = defaultdict(list)

    order = sorted(
        range(len(sets)),
        key=lambda i: (len(sets[i]), i)
    )

    for i in order:

        s = sets[i]
        n = len(s)

        assert n > 0

        need = (
            numerator * n + denominator - 1
        ) // denominator

        prefix = sorted(
            s, key=lambda x: (frequency[x], x)
        )[:n - need + 1]

        candidates = set()

        for x in prefix:

            posting = postings[x]

            start = bisect_left(posting, (need, -1))

            candidates.update(
                j for _, j in posting[start:]
            )

        for j in sorted(candidates):

            m = len(sets[j])
            intersection = len(s & sets[j])
            union = n + m - intersection

            if (
                denominator * intersection
                >= numerator * union
            ):
                yield j, i, intersection, union

        for x in prefix:
            postings[x].append((n, i))


def self_test():

    rng = Random(2026)

    sets = [
        {(i,) for i in range(10)},
        {(i,) for i in range(8)},
        {(i,) for i in range(9)},
        {(i,) for i in range(1, 11)}
    ]

    sets += [
        {
            (i,) for i in rng.sample(
                range(20), rng.randint(1, 20)
            )
        }
        for _ in range(100)
    ]

    found = {
        tuple(sorted((i, j)))
        for i, j, _, _ in similar_pairs(sets)
    }

    expected = {
        (i, j)
        for i in range(len(sets))
        for j in range(i + 1, len(sets))
        if (
            5 * len(sets[i] & sets[j])
            >= 4 * len(sets[i] | sets[j])
        )
    }

    assert found == expected
    assert shingles([1, 2, 3]) == {(1, 2, 3)}

    assert len(shingles(list(range(10)))) == 6

    print(
        "[PASS] Exact prefix search:",
        len(found), "matches against exhaustive search"
    )

    lexer = get_lexer_by_name("c")
    vocab = {}

    a = lexical_tokens(lexer, "int x = 1;", vocab)

    b = lexical_tokens(
        lexer, "int x=1; /* comment */", vocab
    )

    c = lexical_tokens(lexer, "int x=2;", vocab)

    assert a == b
    assert a != c

    print("[PASS] Lexical normalization tests")


def audit(pool, matched, splits, normalized,
          sources, output):

    ps = load(pool / "summary.json")
    ms = load(matched / "summary.json")
    ss = load(splits / "summary.json")
    ns = load(normalized / "summary.json")

    pf = pool / "candidate_pool.jsonl"
    mf = matched / "matched_groups.jsonl"
    sf = splits / "problem_splits.jsonl"

    assert sha(pf.read_bytes()) == ps["candidate_pool_sha256"]

    assert sha(mf.read_bytes()) == \
        ms["file_hashes"]["matched_groups.jsonl"]

    assert sha(sf.read_bytes()) == ss["split_sha256"]

    assert sha((matched / "summary.json").read_bytes()) == \
        ss["matched_summary_sha256"]

    assert ps["candidate_pool_sha256"] == \
        ms["candidate_pool_sha256"] == \
        ns["candidate_pool_sha256"]

    assert ss["split_sha256"] == ns["split_sha256"]

    assert pygments.__version__ == ns["pygments_version"]

    for name, expected in ns["output_hashes"].items():

        assert sha(
            (normalized / name).read_bytes()
        ) == expected, name

    groups = {
        (r["problem_id"], r["language"]):
            set(r["all_candidate_hashes"])
        for r in rows(mf)
    }

    plan = {
        r["problem_id"]: tuple(r["roles"])
        for r in rows(sf)
    }

    expected_issues = {
        (
            r["problem_id"],
            r["language"],
            r["submission_id"],
            r["source_sha256"]
        )
        for r in rows(
            normalized / "lexical_issues.jsonl"
        )
    }

    by_language = defaultdict(list)
    seen = set()

    for r in rows(pf):

        key = (r["problem_id"], r["language"])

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

            by_language[key[1]].append({
                **x,
                "problem_id": key[0]
            })

    assert seen == set(groups)

    output.mkdir(parents=True, exist_ok=False)

    actual_issues = set()
    language_reports = {}
    affected = set()

    for lang in LANGUAGES:

        print(
            f"\n===== {lang}: lexical indexing =====",
            flush=True
        )

        lexer = get_lexer_by_name(lang)
        vocabulary = {}

        cache = {}
        documents = []
        sets = []
        statistics = Counter()
        fold_crossings = Counter()

        for i, r in enumerate(by_language[lang], 1):

            raw = (
                sources / r["source_path"]
            ).read_bytes()

            assert sha(raw) == r["raw_sha256"]

            code = raw.decode("utf-8").strip()

            h = sha(code.encode("utf-8"))

            assert h == r["code_sha256"]

            statistics["verified_records"] += 1

            if h not in cache:

                tokens = lexical_tokens(
                    lexer, code, vocabulary
                )

                if tokens is None:
                    cache[h] = None

                else:
                    cache[h] = len(documents)

                    documents.append({
                        "source_sha256": h,
                        "problems": set(),
                        "verdicts": set()
                    })

                    sets.append(shingles(tokens))

            index = cache[h]

            if index is None:

                actual_issues.add((
                    r["problem_id"],
                    lang,
                    r["submission_id"],
                    h
                ))

                statistics["lexical_review_records"] += 1

            else:

                documents[index]["problems"].add(
                    r["problem_id"]
                )

                documents[index]["verdicts"].add(
                    r["status"]
                )

                statistics["fingerprinted_records"] += 1

            if i % 5000 == 0:
                print(
                    f"Indexed {i}/{len(by_language[lang])}",
                    flush=True
                )

        statistics["unique_documents"] = len(documents)

        print(
            f"Searching {len(documents)} unique documents",
            flush=True
        )

        path = output / f"near_duplicates_{lang}.jsonl"

        with path.open("w", encoding="utf-8") as f:

            for i, j, intersection, union in similar_pairs(sets):

                a, b = documents[i], documents[j]

                problems = a["problems"] | b["problems"]

                statistics["similar_source_pairs"] += 1

                if len(problems) == 1:

                    statistics["within_problem_pairs"] += 1
                    continue

                statistics["cross_problem_pairs"] += 1

                crossing = [
                    fold for fold in range(5)
                    if len({
                        plan[p][fold] for p in problems
                    }) > 1
                ]

                if crossing:

                    statistics["cross_partition_pairs"] += 1
                    affected.update(problems)

                    for fold in crossing:
                        fold_crossings[fold] += 1

                f.write(json.dumps({
                    "language": lang,
                    "source_a_sha256": a["source_sha256"],
                    "source_b_sha256": b["source_sha256"],
                    "problems_a": sorted(a["problems"]),
                    "problems_b": sorted(b["problems"]),
                    "verdicts_a": sorted(a["verdicts"]),
                    "verdicts_b": sorted(b["verdicts"]),
                    "intersection": intersection,
                    "union": union,
                    "jaccard": intersection / union,
                    "crossing_folds": crossing
                }, sort_keys=True) + "\n")

        language_reports[lang] = {
            **dict(statistics),
            "crossing_pairs_by_fold": {
                str(i): fold_crossings[i]
                for i in range(5)
            }
        }

        print(json.dumps(
            language_reports[lang], indent=2
        ), flush=True)

        del sets, cache, vocabulary, documents

    assert actual_issues == expected_issues

    totals = Counter()

    for report in language_reports.values():

        totals.update({
            k: v for k, v in report.items()
            if isinstance(v, int)
        })

    assert totals["verified_records"] == \
        ns["statistics"]["verified_records"]

    assert totals["fingerprinted_records"] == \
        ns["statistics"]["fingerprinted_records"]

    assert totals["lexical_review_records"] == \
        ns["statistics"]["lexical_review_records"]

    report = {
        "version": "1.0.0",
        "shingle_width": 5,
        "jaccard_threshold": 0.80,
        "pygments_version": pygments.__version__,
        "candidate_pool_sha256": ps["candidate_pool_sha256"],
        "split_sha256": ss["split_sha256"],
        "normalized_summary_sha256": sha(
            (normalized / "summary.json").read_bytes()
        ),
        "per_language": language_reports,
        "totals": dict(totals),
        "affected_problems": len(affected),
        "output_hashes": {
            p.name: sha(p.read_bytes())
            for p in sorted(output.glob("*.jsonl"))
        },
        "scope": (
            "Same-language unique source documents; "
            "successfully lexed records only"
        ),
        "semantic_equivalence_established": False,
        "status": "near_duplicate_diagnostic"
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print("\n===== FINAL REPORT =====")
    print(json.dumps(report, indent=2))

    print("[PASS] All source records reconciled")
    print("[PASS] Lexical anomalies match previous audit")
    print("[PASS] Token-shingle similarity search completed")
    print("[PENDING] Component reconstruction and split revision")


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    for name in (
        "pool", "matched", "splits",
        "normalized", "sources", "output"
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
            p.error("All paths required")

        audit(**args)
