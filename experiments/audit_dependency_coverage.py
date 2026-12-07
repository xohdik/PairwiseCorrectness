"""Extended dependency fixtures and development coverage audit."""
import os as _pairwise_os

import argparse
import gzip
import hashlib
import json
import time

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import audit_dependency_extractors as audit
import controlled_leakage_pilot as base
import natural_split_pilot as natural


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

INITIAL = (
    AUDIT / "dependency_extractor_audit_20261205_222822"
    / "dependency_audit.json"
)

LANGUAGES = ("python", "java", "ruby")

FIXTURE_LANGUAGES = (
    "python", "java", "ruby", "javascript"
)

EXPECTED = {
    "exhaustive_branch": {
        "a": False, "b": True, "c": True
    },
    "loop": {
        "a": True, "b": True
    },
    "compound_assignment": {
        "a": True, "b": True
    },
    "repeated_parameter": {
        "a": False
    }
}

FIXTURES = {
    "python": {
        "exhaustive_branch": """def f(a, b, c, flag):
    x = a
    if flag:
        x = b
    else:
        x = c
    y = x
    return y
""",
        "loop": """def f(a, b, flag):
    x = a
    while flag:
        x = b
        flag = False
    y = x
    return y
""",
        "compound_assignment": """def f(a, b):
    x = a
    x += b
    y = x
    return y
""",
        "repeated_parameter": """def f(a):
    x = a
    return x

def g(a):
    y = a
    return y
"""
    },

    "java": {
        "exhaustive_branch": """class T {
    static int f(int a, int b, int c, boolean flag) {
        int x = a;
        if (flag) {
            x = b;
        } else {
            x = c;
        }
        int y = x;
        return y;
    }
}
""",
        "loop": """class T {
    static int f(int a, int b, boolean flag) {
        int x = a;
        while (flag) {
            x = b;
            flag = false;
        }
        int y = x;
        return y;
    }
}
""",
        "compound_assignment": """class T {
    static int f(int a, int b) {
        int x = a;
        x += b;
        int y = x;
        return y;
    }
}
""",
        "repeated_parameter": """class T {
    static int f(int a) {
        int x = a;
        return x;
    }
    static int g(int a) {
        int y = a;
        return y;
    }
}
"""
    },

    "ruby": {
        "exhaustive_branch": """def f(a, b, c, flag)
    x = a
    if flag
        x = b
    else
        x = c
    end
    y = x
    y
end
""",
        "loop": """def f(a, b, flag)
    x = a
    while flag
        x = b
        flag = false
    end
    y = x
    y
end
""",
        "compound_assignment": """def f(a, b)
    x = a
    x += b
    y = x
    y
end
""",
        "repeated_parameter": """def f(a)
    x = a
    x
end

def g(a)
    y = a
    y
end
"""
    },

    "javascript": {
        "exhaustive_branch": """function f(a, b, c, flag) {
    let x = a;
    if (flag) {
        x = b;
    } else {
        x = c;
    }
    let y = x;
    return y;
}
""",
        "loop": """function f(a, b, flag) {
    let x = a;
    while (flag) {
        x = b;
        flag = false;
    }
    let y = x;
    return y;
}
""",
        "compound_assignment": """function f(a, b) {
    let x = a;
    x += b;
    let y = x;
    return y;
}
""",
        "repeated_parameter": """function f(a) {
    let x = a;
    return x;
}
function g(a) {
    let y = a;
    return y;
}
"""
    }
}


def save(path, obj):

    path.write_text(
        json.dumps(
            obj, indent=2, sort_keys=True
        ) + "\n",
        encoding="utf-8"
    )


def file_sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def code_sha(source):

    return hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()


def token_inventory(tree, source, utils):

    # Tree-sitter points use UTF-8 byte columns,
    # not Python character offsets.

    raw = source.encode("utf-8")

    starts = [0]

    for i, value in enumerate(raw):

        if value == 10:

            starts.append(i + 1)

    spans = utils.tree_to_token_index(
        tree.root_node
    )

    index_to_code = {}
    tokens = []

    for index, span in enumerate(spans):

        start, end = span

        sr, sc = start
        er, ec = end

        assert 0 <= sr < len(starts)
        assert 0 <= er < len(starts)

        begin = starts[sr] + sc
        finish = starts[er] + ec

        assert 0 <= begin <= finish <= len(raw)

        text = raw[
            begin:finish
        ].decode("utf-8", errors="strict")

        assert span not in index_to_code

        index_to_code[span] = (index, text)

        tokens.append({
            "index": index,
            "text": text,
            "start": list(start),
            "end": list(end),
            "start_byte": begin,
            "end_byte": finish
        })

    return index_to_code, tokens


def extended_fixtures(output, dfg, utils):

    audit.EXPECTED.update(EXPECTED)

    # Use the same byte-accurate token inventory
    # for fixture and population extraction.

    audit.token_inventory = token_inventory

    results = []

    for language in FIXTURE_LANGUAGES:

        parser = audit.get_parser(language)

        extractor = getattr(
            dfg, "DFG_" + language
        )

        print(f"\n===== EXTENDED {language.upper()} =====")

        for name, source in FIXTURES[language].items():

            r = audit.audit_fixture(
                language, name, source,
                parser, extractor, utils
            )

            if (
                name == "repeated_parameter"
                and "checks" in r
            ):

                lines = source.split("\n")

                g_line = next(
                    i for i, line in enumerate(lines)
                    if "g(" in line
                )

                parameter = [
                    t["index"]
                    for t in r["tokens"]
                    if t["text"] == "a"
                    and t["start"][0] == g_line
                ]

                assert len(parameter) == 1

                observed = (
                    parameter[0]
                    in r["reachable_indices"]
                )

                r["checks"]["g_parameter_a"] = {
                    "parameter_index": parameter[0],
                    "expected_reachable": True,
                    "observed_reachable": observed,
                    "passed": observed
                }

                r["status"] = (
                    "pass"
                    if all(
                        c["passed"]
                        for c in r["checks"].values()
                    )
                    else "dependency_mismatch"
                )

            print(
                f"{name:22s} "
                f"status={r['status']}",
                flush=True
            )

            for variable, check in r.get(
                "checks", {}
            ).items():

                print(
                    f"  {variable}: "
                    f"expected={check['expected_reachable']} "
                    f"observed={check['observed_reachable']}"
                )

            results.append(r)

    assert len(results) == 16

    save(
        output / "extended_fixtures.json",
        {
            "fixtures": results,
            "complete_semantic_validation": False,
            "test_evaluated": False
        }
    )

    return results


def document_inventory(populations, sources, roles):

    documents = {}

    for k in natural.REUSE:

        for r in populations[k]:

            language = r["language"]

            if language not in LANGUAGES:

                continue

            role = r["fold_roles"][0]

            assert role in ("train", "validation")

            for side in ("left", "right"):

                digest = r[side + "_sha256"]

                assert digest in sources
                assert roles[digest] == role

                key = (language, digest)

                record = {
                    "document_id": "code:" + digest,
                    "language": language,
                    "source_sha256": digest,
                    "role": role
                }

                assert documents.setdefault(
                    key, record
                ) == record

    return documents


def extract_document(record, source, parser, extractor, utils):

    started = time.perf_counter()

    result = dict(record)

    assert isinstance(source, str)

    assert code_sha(source) == (
        record["source_sha256"]
    )

    raw = source.encode("utf-8")

    result["source_bytes"] = len(raw)

    try:

        tree = parser.parse(raw)

        result["parser_has_error"] = bool(
            tree.root_node.has_error
        )

        if tree.root_node.has_error:

            result["status"] = "parser_error"

            return result

        mapping, tokens = token_inventory(
            tree, source, utils
        )

        result["syntax_tokens"] = len(tokens)

        extracted, _ = extractor(
            tree.root_node, mapping, {}
        )

        relations = Counter()

        edges = set()

        self_edges = 0
        duplicate_edges = 0

        for entry in extracted:

            assert len(entry) == 5

            name, index, relation, _, dependencies = entry

            index = int(index)

            assert 0 <= index < len(tokens)

            dependent = tokens[index]

            assert dependent["text"] == name

            relations[str(relation)] += 1

            for dependency in dependencies:

                dependency = int(dependency)

                assert 0 <= dependency < len(tokens)

                if index == dependency:

                    self_edges += 1
                    continue

                origin = tokens[dependency]

                edge = (
                    dependent["start_byte"],
                    dependent["end_byte"],
                    origin["start_byte"],
                    origin["end_byte"]
                )

                a, b, c, d = edge

                assert 0 <= a < b <= len(raw)
                assert 0 <= c < d <= len(raw)

                if edge in edges:

                    duplicate_edges += 1

                edges.add(edge)

        result.update({
            "status": (
                "nonempty"
                if edges
                else "empty"
            ),
            "dfg_records": len(extracted),
            "relation_counts": dict(relations),
            "self_edges_removed": self_edges,
            "duplicate_edges_removed": duplicate_edges,
            "directed_nonself_edges": len(edges),

            # Dependent token span followed by
            # its dependency token span.
            "edges": sorted(edges)
        })

    except Exception as exc:

        result.update({
            "status": "extraction_error",
            "error_type": type(exc).__name__,
            "error": str(exc)[:500]
        })

    finally:

        result["elapsed_seconds"] = (
            time.perf_counter() - started
        )

    return result


def pair_coverage(populations, outcomes):

    reports = []

    for k in natural.REUSE:

        for role in ("train", "validation"):

            for language in LANGUAGES:

                counts = Counter()

                for r in populations[k]:

                    if r["language"] != language:

                        continue

                    if r["fold_roles"][0] != role:

                        continue

                    left = outcomes[
                        (language, r["left_sha256"])
                    ]

                    right = outcomes[
                        (language, r["right_sha256"])
                    ]

                    counts["total_pairs"] += 1

                    a = left["status"] in (
                        "nonempty", "empty"
                    )

                    b = right["status"] in (
                        "nonempty", "empty"
                    )

                    if a and b:

                        counts["both_extracted"] += 1

                    if (
                        left["status"] == "nonempty"
                        and right["status"] == "nonempty"
                    ):

                        counts["both_nonempty"] += 1

                    elif (
                        left["status"] == "nonempty"
                        or right["status"] == "nonempty"
                    ):

                        counts["one_nonempty"] += 1

                    else:

                        counts["neither_nonempty"] += 1

                assert counts["total_pairs"] > 0

                assert (
                    counts["both_nonempty"]
                    + counts["one_nonempty"]
                    + counts["neither_nonempty"]
                    == counts["total_pairs"]
                )

                reports.append({
                    "reuse_limit": k,
                    "role": role,
                    "language": language,
                    "total_pairs": counts["total_pairs"],
                    "both_extracted":
                        counts["both_extracted"],
                    "both_nonempty":
                        counts["both_nonempty"],
                    "one_nonempty":
                        counts["one_nonempty"],
                    "neither_nonempty":
                        counts["neither_nonempty"],
                    "both_nonempty_fraction":
                        counts["both_nonempty"]
                        / counts["total_pairs"]
                })

    return reports


def run(output):

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    original = json.loads(
        INITIAL.read_text()
    )

    dfg, utils = audit.load_extractors()

    assert file_sha(
        Path(dfg.__file__)
    ) == original["provenance"][
        "extractor_sha256"
    ]

    assert file_sha(
        Path(utils.__file__)
    ) == original["provenance"][
        "utilities_sha256"
    ]

    print("[PASS] Reference extractor provenance verified")

    fixtures = extended_fixtures(
        output, dfg, utils
    )

    fixture_summary = {}

    for language in FIXTURE_LANGUAGES:

        rows = [
            r for r in fixtures
            if r["language"] == language
        ]

        initial_passed = original[
            "language_summary"
        ][language]["passed_fixtures"]

        extended_passed = sum(
            r["status"] == "pass"
            for r in rows
        )

        fixture_summary[language] = {
            "initial_passed": initial_passed,
            "extended_passed": extended_passed,
            "total_passed":
                initial_passed + extended_passed,
            "total_fixtures": 8
        }

    save(
        output / "fixture_summary.json",
        fixture_summary
    )

    print("\n===== COMBINED FIXTURE SUMMARY =====")

    for language, r in fixture_summary.items():

        print(
            f"{language:12s} "
            f"passed={r['total_passed']}/8"
        )

    # Coverage is descriptive even if some
    # fixtures fail. No model training follows
    # automatically from this audit.

    populations = natural.load_all()

    sources, roles = (
        base.load_source_inventory()
    )

    documents = document_inventory(
        populations, sources, roles
    )

    parsers = {
        language: audit.get_parser(language)
        for language in LANGUAGES
    }

    extractors = {
        language: getattr(
            dfg, "DFG_" + language
        )
        for language in LANGUAGES
    }

    print(
        f"\nDevelopment documents to audit: "
        f"{len(documents)}",
        flush=True
    )

    outcomes = {}
    statistics = defaultdict(Counter)
    edge_counts = defaultdict(list)

    path = output / "dependency_documents.jsonl.gz"

    with gzip.open(
        path, "wt",
        encoding="utf-8",
        compresslevel=4
    ) as f:

        for i, key in enumerate(
            sorted(documents), 1
        ):

            record = documents[key]

            language, digest = key

            r = extract_document(
                record,
                sources[digest],
                parsers[language],
                extractors[language],
                utils
            )

            f.write(
                json.dumps(r, sort_keys=True)
                + "\n"
            )

            outcomes[key] = {
                "status": r["status"]
            }

            stat = statistics[
                (language, record["role"])
            ]

            stat["documents"] += 1
            stat[r["status"]] += 1

            stat["directed_nonself_edges"] += (
                r.get("directed_nonself_edges", 0)
            )

            stat["self_edges_removed"] += (
                r.get("self_edges_removed", 0)
            )

            stat["duplicate_edges_removed"] += (
                r.get("duplicate_edges_removed", 0)
            )

            if r["status"] in (
                "nonempty", "empty"
            ):

                edge_counts[
                    (language, record["role"])
                ].append(
                    r["directed_nonself_edges"]
                )

            if i % 1000 == 0:

                print(
                    f"Audited {i}/{len(documents)} documents",
                    flush=True
                )

    assert len(outcomes) == len(documents)

    document_reports = []

    print("\n===== DEVELOPMENT DOCUMENT COVERAGE =====")

    for key, counts in sorted(
        statistics.items()
    ):

        language, role = key

        total = counts["documents"]

        assert total == sum(
            counts[s] for s in (
                "nonempty",
                "empty",
                "parser_error",
                "extraction_error"
            )
        )

        values = np.asarray(
            edge_counts[key], dtype=float
        )

        report = {
            "language": language,
            "role": role,
            **dict(counts),
            "nonempty_fraction":
                counts["nonempty"] / total,
            "edge_count_median": (
                float(np.median(values))
                if len(values)
                else None
            )
        }

        document_reports.append(report)

        print(
            f"{language:8s} "
            f"{role:10s} "
            f"docs={total:6d} "
            f"nonempty={counts['nonempty']:6d} "
            f"empty={counts['empty']:5d} "
            f"parse_errors={counts['parser_error']:5d} "
            f"extract_errors={counts['extraction_error']:5d}"
        )

    pairs = pair_coverage(
        populations, outcomes
    )

    assert len(pairs) == 24

    print("\n===== PAIR COVERAGE: k=1 =====")

    for r in pairs:

        if r["reuse_limit"] != 1:

            continue

        print(
            f"{r['language']:8s} "
            f"{r['role']:10s} "
            f"both_nonempty="
            f"{r['both_nonempty']}/{r['total_pairs']} "
            f"fraction="
            f"{r['both_nonempty_fraction']:.4f}"
        )

    report = {
        "scope":
            "exploratory_dependency_extraction_coverage",
        "languages": list(LANGUAGES),
        "document_count": len(documents),
        "fixture_summary": fixture_summary,
        "document_coverage": document_reports,
        "pair_coverage": pairs,
        "edge_orientation":
            "dependent_to_dependency",
        "edge_representation":
            "UTF-8_byte_span_pairs",
        "extractor_sha256":
            file_sha(Path(dfg.__file__)),
        "utilities_sha256":
            file_sha(Path(utils.__file__)),
        "initial_audit_sha256":
            file_sha(INITIAL),
        "script_sha256":
            file_sha(Path(__file__)),
        "dependency_documents_sha256":
            file_sha(path),
        "semantic_correctness_certified": False,
        "token_alignment_completed": False,
        "test_evaluated": False
    }

    save(output / "summary.json", report)

    print("[PASS] All 16 extended fixture outcomes recorded")
    print("[PASS] Original extractor fingerprints preserved")
    print("[PASS] Development dependency coverage audited")
    print("[PASS] UTF-8 dependency spans recorded")
    print("[PASS] Failed and empty extractions retained")
    print("[PASS] All 24 pair-coverage strata reconciled")
    print("[PASS] No held-out test evaluation")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output",
        required=True,
        type=Path
    )

    run(p.parse_args().output)
