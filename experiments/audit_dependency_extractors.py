"""Development audit of existing language-specific DFG extractors."""
import os as _pairwise_os

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import sys
from collections import defaultdict
from pathlib import Path

from tree_sitter import Language, Parser

REFERENCE = Path(
    (str(Path(__file__).resolve().parents[1] / "dependencies/graphcodebert_dfg"))
).resolve()

LANGUAGES = {
    "python": "tree_sitter_python",
    "java": "tree_sitter_java",
    "javascript": "tree_sitter_javascript",
    "ruby": "tree_sitter_ruby",
    "c": "tree_sitter_c",
    "cpp": "tree_sitter_cpp"
}

# These fixtures test selected explicit value-flow
# relationships, not complete language semantics.

FIXTURES = {
    "python": {
        "chain": """def f(a):
    x = a
    y = x
    return y
""",
        "overwrite": """def f(a, b):
    x = a
    x = b
    y = x
    return y
""",
        "branch": """def f(a, b, flag):
    x = a
    if flag:
        x = b
    y = x
    return y
""",
        "scope": """def f(a):
    x = a
    return x

def g(b):
    x = b
    y = x
    return y
"""
    },

    "java": {
        "chain": """class T {
    static int f(int a) {
        int x = a;
        int y = x;
        return y;
    }
}
""",
        "overwrite": """class T {
    static int f(int a, int b) {
        int x = a;
        x = b;
        int y = x;
        return y;
    }
}
""",
        "branch": """class T {
    static int f(int a, int b, boolean flag) {
        int x = a;
        if (flag) {
            x = b;
        }
        int y = x;
        return y;
    }
}
""",
        "scope": """class T {
    static int f(int a) {
        int x = a;
        return x;
    }
    static int g(int b) {
        int x = b;
        int y = x;
        return y;
    }
}
"""
    },

    "javascript": {
        "chain": """function f(a) {
    let x = a;
    let y = x;
    return y;
}
""",
        "overwrite": """function f(a, b) {
    let x = a;
    x = b;
    let y = x;
    return y;
}
""",
        "branch": """function f(a, b, flag) {
    let x = a;
    if (flag) {
        x = b;
    }
    let y = x;
    return y;
}
""",
        "scope": """function f(a) {
    let x = a;
    return x;
}
function g(b) {
    let x = b;
    let y = x;
    return y;
}
"""
    },

    "ruby": {
        "chain": """def f(a)
    x = a
    y = x
    y
end
""",
        "overwrite": """def f(a, b)
    x = a
    x = b
    y = x
    y
end
""",
        "branch": """def f(a, b, flag)
    x = a
    if flag
        x = b
    end
    y = x
    y
end
""",
        "scope": """def f(a)
    x = a
    x
end
def g(b)
    x = b
    y = x
    y
end
"""
    },

    "c": {
        "chain": """int f(int a) {
    int x = a;
    int y = x;
    return y;
}
""",
        "overwrite": """int f(int a, int b) {
    int x = a;
    x = b;
    int y = x;
    return y;
}
""",
        "branch": """int f(int a, int b, int flag) {
    int x = a;
    if (flag) {
        x = b;
    }
    int y = x;
    return y;
}
""",
        "scope": """int f(int a) {
    int x = a;
    return x;
}
int g(int b) {
    int x = b;
    int y = x;
    return y;
}
"""
    }
}

FIXTURES["cpp"] = dict(FIXTURES["c"])

EXPECTED = {
    "chain": {"a": True},
    "overwrite": {"a": False, "b": True},
    "branch": {"a": True, "b": True},
    "scope": {"a": False, "b": True}
}


def sha(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def package_version(name):

    try:
        return importlib.metadata.version(name)

    except importlib.metadata.PackageNotFoundError:
        return None


def get_parser(language):

    grammar = importlib.import_module(
        LANGUAGES[language]
    )

    lang = Language(grammar.language())

    return Parser(lang)


def load_extractors():

    assert REFERENCE.is_dir(), REFERENCE

    assert (REFERENCE / "DFG.py").is_file()

    sys.path.insert(0, str(REFERENCE.parent))

    dfg = importlib.import_module("graphcodebert_dfg.DFG")

    utils = importlib.import_module(
        "graphcodebert_dfg.utils"
    )

    assert Path(
        dfg.__file__
    ).resolve().parent == REFERENCE

    assert Path(
        utils.__file__
    ).resolve().parent == REFERENCE

    return dfg, utils


def token_inventory(tree, source, utils):

    spans = utils.tree_to_token_index(
        tree.root_node
    )

    raw = source.encode("utf-8")

    lines = raw.splitlines(keepends=True)

    offsets = [0]

    for line in lines:

        offsets.append(
            offsets[-1] + len(line)
        )

    index_to_code = {}

    records = []

    for i, span in enumerate(spans):

        start, end = span

        sr, sc = start
        er, ec = end

        begin = offsets[sr] + sc
        finish = offsets[er] + ec

        assert 0 <= begin <= finish <= len(raw)

        text = raw[
            begin:finish
        ].decode("utf-8")

        assert span not in index_to_code

        index_to_code[span] = (i, text)

        records.append({
            "index": i,
            "text": text,
            "start": list(start),
            "end": list(end),
            "start_byte": begin,
            "end_byte": finish
        })

    return index_to_code, records


def reachable(start, edges):

    seen = set()
    stack = [start]

    while stack:

        node = stack.pop()

        if node in seen:
            continue

        seen.add(node)

        stack.extend(
            edges.get(node, ())
        )

    return seen


def audit_fixture(
    language, name, source, parser,
    extractor, utils
):

    tree = parser.parse(
        source.encode("utf-8")
    )

    report = {
        "language": language,
        "fixture": name,
        "source": source,
        "parser_has_error":
            bool(tree.root_node.has_error),
        "expected_dependencies":
            EXPECTED[name]
    }

    if tree.root_node.has_error:

        report["status"] = "parser_failure"

        return report

    if extractor is None:

        report["status"] = "extractor_unavailable"

        return report

    index_to_code, tokens = token_inventory(
        tree, source, utils
    )

    report["tokens"] = tokens

    try:

        extracted, _ = extractor(
            tree.root_node,
            index_to_code,
            {}
        )

        adjacency = defaultdict(set)

        records = []

        relations = defaultdict(int)

        for edge in extracted:

            assert len(edge) == 5, edge

            name_, index, relation, names, deps = edge

            index = int(index)

            deps = [
                int(i) for i in deps
            ]

            assert 0 <= index < len(tokens)

            assert all(
                0 <= i < len(tokens)
                for i in deps
            )

            assert tokens[index]["text"] == name_, (
                "DFG token-name mismatch",
                edge,
                tokens[index]
            )

            relations[str(relation)] += 1

            for d in deps:

                if index != d:

                    adjacency[index].add(d)

            records.append({
                "name": str(name_),
                "index": index,
                "relation": str(relation),
                "dependency_names": list(names),
                "dependency_indices": deps
            })

        assert records, "No DFG records returned"

        # The first y occurrence is its assignment.
        # The first a/b occurrence is the parameter.

        y_index = next(
            t["index"] for t in tokens
            if t["text"] == "y"
        )

        ancestors = reachable(
            y_index, adjacency
        )

        checks = {}

        for variable, expected in EXPECTED[name].items():

            parameter = next(
                t["index"] for t in tokens
                if t["text"] == variable
            )

            observed = parameter in ancestors

            checks[variable] = {
                "parameter_index": parameter,
                "expected_reachable": expected,
                "observed_reachable": observed,
                "passed": observed == expected
            }

        report.update({
            "status": (
                "pass"
                if all(
                    v["passed"]
                    for v in checks.values()
                )
                else "dependency_mismatch"
            ),
            "target_index": y_index,
            "reachable_indices": sorted(ancestors),
            "checks": checks,
            "dfg_records": records,
            "relation_counts": dict(relations),
            "directed_nonself_edges": sum(
                len(v) for v in adjacency.values()
            )
        })

    except Exception as exc:

        report.update({
            "status": "extraction_failure",
            "error_type": type(exc).__name__,
            "error": str(exc)
        })

    return report


def run(output):

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    dfg, utils = load_extractors()

    functions = sorted(
        name for name in dir(dfg)
        if name.startswith("DFG_")
        and callable(getattr(dfg, name))
    )

    provenance = {
        "python_version": sys.version,
        "extractor_source": str(
            Path(dfg.__file__).resolve()
        ),
        "extractor_sha256": sha(
            Path(dfg.__file__)
        ),
        "utilities_sha256": sha(
            Path(utils.__file__)
        ),
        "audit_script_sha256": sha(
            Path(__file__)
        ),
        "available_extractors": functions,
        "tree_sitter_version":
            package_version("tree-sitter"),
        "grammar_versions": {
            language: package_version(module)
            for language, module in LANGUAGES.items()
        },
        "dataset_accessed": False,
        "test_evaluated": False
    }

    print("Available extractors:", functions)

    results = []
    language_summary = {}

    for language in LANGUAGES:

        parser = get_parser(language)

        extractor = getattr(
            dfg, "DFG_" + language, None
        )

        reports = []

        print(f"\n===== {language.upper()} =====")

        for name, source in FIXTURES[language].items():

            report = audit_fixture(
                language,
                name,
                source,
                parser,
                extractor,
                utils
            )

            reports.append(report)

            print(
                f"{name:12s} "
                f"status={report['status']} "
                f"edges={report.get('directed_nonself_edges', 0)}"
            )

            for variable, check in report.get(
                "checks", {}
            ).items():

                print(
                    f"  y <- {variable}: "
                    f"expected={check['expected_reachable']} "
                    f"observed={check['observed_reachable']} "
                    f"passed={check['passed']}"
                )

            if "error" in report:

                print("  Error:", report["error"])

        results.extend(reports)

        passed = sum(
            r["status"] == "pass"
            for r in reports
        )

        language_summary[language] = {
            "extractor_available":
                extractor is not None,
            "fixtures": len(reports),
            "passed_fixtures": passed,
            "all_selected_fixtures_passed":
                passed == len(reports),
            "parser_failures": sum(
                r["parser_has_error"]
                for r in reports
            )
        }

    assert len(results) == 24

    report = {
        "provenance": provenance,
        "language_summary": language_summary,
        "fixtures": results,
        "scope":
            "selected synthetic dependency relations",
        "complete_semantic_validation": False,
        "test_evaluated": False
    }

    path = output / "dependency_audit.json"

    path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True
        ) + "\n"
    )

    print("\n===== DEPENDENCY AUDIT SUMMARY =====")

    for language, s in language_summary.items():

        print(
            f"{language:12s} "
            f"extractor={s['extractor_available']} "
            f"passed={s['passed_fixtures']}"
            f"/{s['fixtures']} "
            f"parser_errors={s['parser_failures']}"
        )

    print("[PASS] All 24 fixture outcomes recorded")
    print("[PASS] Extractor provenance recorded")
    print("[PASS] Missing extractors explicitly reported")
    print("[PASS] No dataset or test population accessed")
    print("Report SHA256:", sha(path))
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output",
        required=True,
        type=Path
    )

    run(p.parse_args().output)
