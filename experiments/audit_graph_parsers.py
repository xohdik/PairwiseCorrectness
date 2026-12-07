"""Development-only multilingual syntax-tree audit."""
import os as _pairwise_os

import argparse
import hashlib
import importlib.metadata as md
import json
import sys
import time

from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(
    0,
    (str(Path(__file__).resolve().parents[1] / "dependencies/historical_parser"))
)

from parser_utils import get_parser, get_language

AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

CACHE = AUDIT / "embedding_cache_fold0_v1_20261204_161409"

SOURCE = Path(
    (_pairwise_os.environ['CODENET_ROOT'] + '/data')
).resolve()

LANGUAGES = (
    "c", "cpp", "java",
    "javascript", "python", "ruby"
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def parse_stats(parser, source):

    tree = parser.parse(source)

    root = tree.root_node

    stack = [(root, 0)]

    nodes = 0
    named_nodes = 0
    errors = 0
    missing = 0
    depth = 0

    while stack:

        node, level = stack.pop()

        nodes += 1
        named_nodes += int(node.is_named)
        errors += int(node.is_error)
        missing += int(node.is_missing)

        depth = max(depth, level)

        assert (
            0 <= node.start_byte
            <= node.end_byte
            <= len(source)
        )

        stack.extend(
            (child, level + 1)
            for child in node.children
        )

    return {
        "root_type": root.type,
        "has_error": bool(root.has_error),
        "nodes": nodes,
        "named_nodes": named_nodes,
        "tree_edges": nodes - 1,
        "error_nodes": errors,
        "missing_nodes": missing,
        "maximum_depth": depth
    }


def self_test(parsers):

    valid = {
        "c": b"int main(){return 0;}",
        "cpp": b"int main(){return 0;}",
        "java": b"class A { int f(){return 1;} }",
        "javascript": b"function f(){return 1;}",
        "python": b"def f():\n    return 1\n",
        "ruby": b"def f\n  1\nend\n"
    }

    for lang, source in valid.items():

        result = parse_stats(
            parsers[lang], source
        )

        assert not result["has_error"]
        assert result["nodes"] > 1

        assert result["tree_edges"] == (
            result["nodes"] - 1
        )

        malformed = parse_stats(
            parsers[lang], b"("
        )

        assert malformed["has_error"]

        print(
            "[PASS]", lang,
            "valid and malformed parser tests"
        )


def run(output):

    started = time.perf_counter()

    parsers = {
        lang: get_parser(lang)
        for lang in LANGUAGES
    }

    versions = {
        lang: {
            "package_version":
                md.version("tree-sitter-" + lang),
            "grammar_abi":
                get_language(lang).version
        }
        for lang in LANGUAGES
    }

    self_test(parsers)

    summary = load(CACHE / "summary.json")
    plan = load(CACHE / "plan.json")

    assert summary["test_encoded"] is False

    assert sha(
        (CACHE / "plan.json").read_bytes()
    ) == summary["plan_sha256"]

    output.mkdir(
        parents=True, exist_ok=False
    )

    totals = defaultdict(Counter)
    by_role = defaultdict(Counter)

    canonical_cache = {}
    raw_cache = {}

    seen = set()
    processed = 0

    path = output / "parser_records.jsonl"

    with path.open("w", encoding="utf-8") as f:

        for shard in (0, 1):

            manifest_path = (
                CACHE / f"manifest_{shard}.json"
            )

            assert sha(
                manifest_path.read_bytes()
            ) == plan["manifest_hashes"][
                manifest_path.name
            ]

            for d in load(manifest_path):

                if d["kind"] != "code":
                    continue

                role = d["role"]

                assert role in (
                    "train", "validation"
                )

                for alias in d["aliases"]:

                    pid, lang, sid = alias["key"]

                    key = (pid, lang, sid)

                    assert key not in seen
                    seen.add(key)

                    assert lang in parsers

                    source_path = (
                        SOURCE / alias["source_path"]
                    ).resolve()

                    assert source_path.is_relative_to(
                        SOURCE
                    )

                    raw = source_path.read_bytes()

                    raw_hash = sha(raw)

                    assert raw_hash == (
                        alias["raw_sha256"]
                    )

                    canonical = (
                        raw.decode("utf-8")
                        .strip()
                        .encode("utf-8")
                    )

                    code_hash = sha(canonical)

                    assert code_hash == (
                        d["source_sha256"]
                    )

                    raw_key = (lang, raw_hash)

                    canonical_key = (
                        lang, code_hash
                    )

                    if raw_key not in raw_cache:

                        raw_cache[raw_key] = parse_stats(
                            parsers[lang], raw
                        )

                    if canonical_key not in canonical_cache:

                        if raw == canonical:

                            canonical_cache[
                                canonical_key
                            ] = raw_cache[raw_key]

                        else:

                            canonical_cache[
                                canonical_key
                            ] = parse_stats(
                                parsers[lang],
                                canonical
                            )

                    a = raw_cache[raw_key]
                    b = canonical_cache[canonical_key]

                    stats = totals[lang]

                    stats["records"] += 1

                    stats["raw_clean"] += int(
                        not a["has_error"]
                    )

                    stats["canonical_clean"] += int(
                        not b["has_error"]
                    )

                    stats["raw_parse_error"] += int(
                        a["has_error"]
                    )

                    stats["canonical_parse_error"] += int(
                        b["has_error"]
                    )

                    stats["clean_to_error"] += int(
                        not a["has_error"]
                        and b["has_error"]
                    )

                    stats["error_to_clean"] += int(
                        a["has_error"]
                        and not b["has_error"]
                    )

                    stats["node_count_changed"] += int(
                        a["nodes"] != b["nodes"]
                    )

                    stats["maximum_canonical_nodes"] = max(
                        stats["maximum_canonical_nodes"],
                        b["nodes"]
                    )

                    by_role[role]["records"] += 1

                    by_role[role]["canonical_clean"] += int(
                        not b["has_error"]
                    )

                    record = {
                        "problem_id": pid,
                        "language": lang,
                        "submission_id": sid,
                        "role": role,
                        "source_sha256": code_hash,
                        "raw_sha256": raw_hash,
                        "raw_parse": a,
                        "canonical_parse": b
                    }

                    f.write(json.dumps(
                        record, sort_keys=True
                    ) + "\n")

                    processed += 1

                    if processed % 5000 == 0:

                        print(
                            f"Audited {processed}/62290",
                            flush=True
                        )

    assert processed == len(seen) == 62290

    assert set(totals) == set(LANGUAGES)

    assert by_role["train"]["records"] == 49790
    assert by_role["validation"]["records"] == 12500

    per_language = {}

    for lang, c in sorted(totals.items()):

        assert (
            c["canonical_clean"]
            + c["canonical_parse_error"]
        ) == c["records"]

        per_language[lang] = dict(c)

        per_language[lang][
            "canonical_clean_fraction"
        ] = (
            c["canonical_clean"] / c["records"]
        )

    report = {
        "purpose": "graph_parser_development_audit",
        "tree_sitter_version":
            md.version("tree-sitter"),
        "grammars": versions,
        "source_records": processed,
        "unique_language_canonical_sources":
            len(canonical_cache),
        "unique_language_raw_sources":
            len(raw_cache),
        "canonical_clean": sum(
            c["canonical_clean"]
            for c in totals.values()
        ),
        "canonical_parse_errors": sum(
            c["canonical_parse_error"]
            for c in totals.values()
        ),
        "clean_to_error": sum(
            c["clean_to_error"]
            for c in totals.values()
        ),
        "per_language": per_language,
        "per_role": {
            k: dict(v)
            for k, v in by_role.items()
        },
        "historical_parser_sha256": sha(
            Path(
                (str(Path(__file__).resolve().parents[1] / "dependencies/historical_parser/parser_utils.py"))
            ).read_bytes()
        ),
        "records_sha256": sha(path.read_bytes()),
        "elapsed_seconds":
            time.perf_counter() - started,
        "population_changed": False,
        "test_parsed": False,
        "data_flow_validated": False
    }

    (output / "summary.json").write_text(
        json.dumps(
            report, indent=2, sort_keys=True
        ) + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] All development records audited")
    print("[PASS] Raw and canonical source hashes verified")
    print("[PASS] No automatic sample exclusion")
    print("[PASS] Held-out test sources not parsed")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output", type=Path, required=True
    )

    run(p.parse_args().output)
