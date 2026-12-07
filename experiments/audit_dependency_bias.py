"""Audit dependency coverage by verdict and verify cache compatibility."""
import os as _pairwise_os

import argparse
import gzip
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import train_pairwise_pilot as pilot
import train_structural_pilot as graph
import natural_split_pilot as natural

AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

DEPENDENCY = (
    AUDIT / "dependency_coverage_audit_20261205_223224"
)

LANGUAGES = ("python", "java", "ruby")


def sha(path):

    digest = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load(path):

    return json.loads(path.read_text())


def save(path, data):

    path.write_text(
        json.dumps(data, indent=2, sort_keys=True)
        + "\n"
    )


def rows(path):

    with path.open() as f:
        for line in f:
            yield json.loads(line)


def describe(values):

    if not values:
        return None

    x = np.asarray(values, dtype=float)

    return {
        "count": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p25": float(np.quantile(x, .25)),
        "p75": float(np.quantile(x, .75)),
        "p90": float(np.quantile(x, .90))
    }


def run(output):

    output.mkdir(parents=True, exist_ok=False)

    source_summary = load(
        DEPENDENCY / "summary.json"
    )

    dependency_path = (
        DEPENDENCY / "dependency_documents.jsonl.gz"
    )

    assert sha(dependency_path) == (
        source_summary["dependency_documents_sha256"]
    )

    dependencies = {}

    with gzip.open(
        dependency_path, "rt", encoding="utf-8"
    ) as f:

        for line in f:

            r = json.loads(line)

            key = (
                r["language"],
                r["source_sha256"]
            )

            assert key not in dependencies

            dependencies[key] = r

    assert len(dependencies) == 30114

    print("[PASS] Dependency archive verified")

    # Load graph metadata, not GPU node features.

    graphs = {}

    graph_files = sorted(
        graph.GRAPH.glob("shard_*/graphs.jsonl")
    )

    assert len(graph_files) == 2

    for path in graph_files:

        for r in rows(path):

            key = (
                r["language"],
                r["source_sha256"]
            )

            assert key not in graphs

            graphs[key] = r

    assert len(graphs) == 62263

    # Load the original window-embedding inventory.

    embeddings = {}

    embedding_files = sorted(
        pilot.CACHE.glob("shard_*/documents.jsonl")
    )

    assert len(embedding_files) == 2

    for path in embedding_files:

        for r in rows(path):

            doc = r["document_id"]

            assert doc not in embeddings

            embeddings[doc] = r

    assert len(embeddings) == 63986

    for key, r in dependencies.items():

        g = graphs[key]

        e = embeddings[r["document_id"]]

        assert r["source_sha256"] == (
            g["source_sha256"]
        )

        assert r["source_sha256"] == (
            e["source_sha256"]
        )

        assert r["role"] == g["role"] == e["role"]

        assert g["token_ids_sha256"] == (
            e["token_ids_sha256"]
        )

        assert g["parser_has_error"] == (
            r.get("parser_has_error", False)
        )

        content = g["content_tokens"]

        nodes = g["node_end"] - g["node_start"]

        assert content > 0

        assert nodes == (content + 14) // 15

    print("[PASS] All 30,114 dependency documents aligned")
    print("[PASS] Structural and window token hashes agree")
    print("[PASS] Contextual node counts verified")

    # k=1 supplies the complete development
    # source inventory with minimal deliberate reuse.

    populations = natural.load_all()

    records = populations[1]

    verdicts = defaultdict(set)

    pair_stats = defaultdict(Counter)

    for r in records:

        language = r["language"]

        if language not in LANGUAGES:
            continue

        role = r["fold_roles"][0]

        assert role in ("train", "validation")

        accepted = (
            "right" if r["label"] else "left"
        )

        wrong = (
            "left" if accepted == "right"
            else "right"
        )

        assert r[accepted + "_id"] == (
            r["accepted_id"]
        )

        assert r[wrong + "_id"] == (
            r["wrong_answer_id"]
        )

        a = (
            language,
            r[accepted + "_sha256"]
        )

        w = (
            language,
            r[wrong + "_sha256"]
        )

        verdicts[a].add("Accepted")
        verdicts[w].add("Wrong Answer")

        for side in ("left", "right"):

            key = (
                language,
                r[side + "_sha256"]
            )

            assert dependencies[key]["role"] == role

            assert graphs[key]["content_tokens"] + 2 == (
                r[side + "_tokens"]
            )

        a_nonempty = (
            dependencies[a]["status"] == "nonempty"
        )

        w_nonempty = (
            dependencies[w]["status"] == "nonempty"
        )

        s = pair_stats[(language, role)]

        s["pairs"] += 1

        if a_nonempty and w_nonempty:
            s["both_nonempty"] += 1

        elif a_nonempty:
            s["accepted_only"] += 1

        elif w_nonempty:
            s["wrong_answer_only"] += 1

        else:
            s["neither_nonempty"] += 1

    assert set(verdicts) == set(dependencies)

    # Retain mixed-verdict entities separately
    # if any exist in the verified population.

    stats = defaultdict(Counter)
    lengths = defaultdict(list)
    densities = defaultdict(list)
    edge_counts = defaultdict(list)

    for key, r in dependencies.items():

        v = verdicts[key]

        verdict = (
            next(iter(v))
            if len(v) == 1
            else "Mixed"
        )

        group = (
            r["language"],
            r["role"],
            verdict
        )

        s = stats[group]

        s["documents"] += 1
        s[r["status"]] += 1

        content = graphs[key]["content_tokens"]

        lengths[group].append(content)

        if r["status"] in ("nonempty", "empty"):

            edges = r["directed_nonself_edges"]

            edge_counts[group].append(edges)

            densities[group].append(
                100.0 * edges / content
            )

    document_report = []

    print("\n===== COVERAGE BY VERDICT =====")

    for group, counts in sorted(stats.items()):

        language, role, verdict = group

        total = counts["documents"]

        assert total == sum(
            counts[k] for k in (
                "nonempty",
                "empty",
                "parser_error",
                "extraction_error"
            )
        )

        fraction = counts["nonempty"] / total

        report = {
            "language": language,
            "role": role,
            "verdict": verdict,
            "counts": dict(counts),
            "nonempty_fraction": fraction,
            "content_tokens":
                describe(lengths[group]),
            "dependency_edges":
                describe(edge_counts[group]),
            "dependency_edges_per_100_tokens":
                describe(densities[group])
        }

        document_report.append(report)

        print(
            f"{language:8s} "
            f"{role:10s} "
            f"{verdict:12s} "
            f"docs={total:5d} "
            f"coverage={fraction:.4f} "
            f"empty={counts['empty']:4d} "
            f"parse_error={counts['parser_error']:4d} "
            f"extract_error={counts['extraction_error']:3d} "
            f"median_edges_per_100_tokens="
            f"{np.median(densities[group]):.4f}"
        )

    assert sum(
        r["counts"]["documents"]
        for r in document_report
    ) == 30114

    coverage_index = {
        (
            r["language"],
            r["role"],
            r["verdict"]
        ): r
        for r in document_report
    }

    print("\n===== VERDICT COVERAGE GAPS =====")

    differences = []

    for language in LANGUAGES:

        for role in ("train", "validation"):

            a = coverage_index[
                (language, role, "Accepted")
            ]

            w = coverage_index[
                (language, role, "Wrong Answer")
            ]

            delta = (
                a["nonempty_fraction"]
                - w["nonempty_fraction"]
            )

            differences.append({
                "language": language,
                "role": role,
                "accepted_minus_wrong_answer":
                    float(delta)
            })

            print(
                f"{language:8s} "
                f"{role:10s} "
                f"coverage_gap={delta*100:+.3f} pp"
            )

    pair_report = []

    print("\n===== PAIRED EXTRACTION ASYMMETRY =====")

    for (language, role), s in sorted(
        pair_stats.items()
    ):

        assert s["pairs"] == sum(
            s[k] for k in (
                "both_nonempty",
                "accepted_only",
                "wrong_answer_only",
                "neither_nonempty"
            )
        )

        # A simple diagnostic that ranks the
        # program with a nonempty graph higher.
        # Assign half-credit when both agree.

        correct = s["accepted_only"]

        tied = (
            s["both_nonempty"]
            + s["neither_nonempty"]
        )

        accuracy = (
            correct + 0.5 * tied
        ) / s["pairs"]

        pair_report.append({
            "language": language,
            "role": role,
            **dict(s),
            "coverage_only_tie_neutral_accuracy":
                accuracy
        })

        print(
            f"{language:8s} "
            f"{role:10s} "
            f"pairs={s['pairs']:5d} "
            f"AC_only={s['accepted_only']:4d} "
            f"WA_only={s['wrong_answer_only']:4d} "
            f"coverage_only_accuracy={accuracy:.4f}"
        )

    report = {
        "purpose":
            "heuristic_dependency_coverage_bias_audit",
        "document_count": len(dependencies),
        "document_coverage": document_report,
        "coverage_gaps": differences,
        "pair_asymmetry": pair_report,
        "dependency_archive_sha256":
            sha(dependency_path),
        "graph_cache_summary_sha256":
            sha(graph.GRAPH / "summary.json"),
        "embedding_cache_summary_sha256":
            sha(pilot.CACHE / "summary.json"),
        "graph_metadata_hashes": {
            str(p.relative_to(graph.GRAPH)): sha(p)
            for p in graph_files
        },
        "embedding_metadata_hashes": {
            str(p.relative_to(pilot.CACHE)): sha(p)
            for p in embedding_files
        },
        "semantic_correctness_certified": False,
        "dependency_endpoint_alignment_completed": False,
        "test_evaluated": False
    }

    save(output / "summary.json", report)

    print("[PASS] Verdict-specific coverage reconciled")
    print("[PASS] Pairwise extraction asymmetry quantified")
    print("[PASS] Length-normalized edge statistics retained")
    print("[PASS] No held-out test evaluation")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output", type=Path, required=True
    )

    run(p.parse_args().output)
