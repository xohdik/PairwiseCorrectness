"""Align heuristic dependency spans with existing contextual nodes."""
import os as _pairwise_os

import argparse
import gzip
import hashlib
import json
import math
import random
import time

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from transformers import AutoTokenizer

import train_pairwise_pilot as pilot
import train_structural_pilot as graph
import build_structural_cache as structural
import controlled_leakage_pilot as base
import natural_split_pilot as natural


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

DEPENDENCY = (
    AUDIT / "dependency_coverage_audit_20261205_223224"
)

BIAS = (
    AUDIT / "dependency_bias_audit_20261205_223943"
)

LANGUAGES = ("python", "java", "ruby")

BLOCK = 15


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


def digest(value):

    return hashlib.sha256(value).hexdigest()


def load(path):

    return json.loads(path.read_text())


def save(path, value):

    path.write_text(
        json.dumps(
            value, indent=2, sort_keys=True
        ) + "\n"
    )


def rows(path):

    with path.open() as f:

        for line in f:

            yield json.loads(line)


def edge(a, b):

    return tuple(sorted((a, b)))


def degree(edges):

    result = Counter()

    for a, b in edges:

        result[a] += 1
        result[b] += 1

    return result


def validate_edges(edges, nodes):

    assert len(edges) == len(set(edges))

    for a, b in edges:

        assert 0 <= a < b < nodes

        # Sequential edges are provided
        # separately by the original model.
        assert b - a > 1


def rewire(edges, key):

    original = set(edges)

    current = sorted(original)

    active = set(current)

    n = len(current)

    seed = int(
        digest(
            ("HDF-rewire-v1:" + key).encode()
        )[:16],
        16
    )

    rng = random.Random(seed)

    attempted = 0
    accepted = 0

    if n >= 2:

        for _ in range(10 * n):

            if accepted >= 3 * n:
                break

            attempted += 1

            i, j = rng.sample(range(n), 2)

            a, b = current[i]
            c, d = current[j]

            if len({a, b, c, d}) != 4:
                continue

            if rng.randrange(2):

                e1 = edge(a, c)
                e2 = edge(b, d)

            else:

                e1 = edge(a, d)
                e2 = edge(b, c)

            if e1 == e2:
                continue

            if e1[1] - e1[0] <= 1:
                continue

            if e2[1] - e2[0] <= 1:
                continue

            if e1 in active or e2 in active:
                continue

            active.remove(current[i])
            active.remove(current[j])

            active.add(e1)
            active.add(e2)

            current[i] = e1
            current[j] = e2

            accepted += 1

    randomized = sorted(active)

    assert len(randomized) == n

    assert degree(original) == degree(randomized)

    changed = len(
        original - set(randomized)
    )

    return randomized, {
        "attempted_swaps": attempted,
        "accepted_swaps": accepted,
        "changed_edges": changed,
        "original_edges": n,
        "changed_fraction": (
            changed / n if n else 0.0
        )
    }


def token_hash_candidates(ids):

    # Identify the existing cache's serialization
    # convention by exact SHA-256 agreement.
    # No token sequence may be accepted on length alone.

    return {
        "json_default": digest(
            json.dumps(ids).encode()
        ),
        "json_compact": digest(
            json.dumps(
                ids, separators=(",", ":")
            ).encode()
        ),
        "numpy_int32_le": digest(
            np.asarray(ids, dtype="<i4").tobytes()
        ),
        "numpy_int64_le": digest(
            np.asarray(ids, dtype="<i8").tobytes()
        ),
        "numpy_int32_be": digest(
            np.asarray(ids, dtype=">i4").tobytes()
        ),
        "numpy_int64_be": digest(
            np.asarray(ids, dtype=">i8").tobytes()
        ),
        "space_separated": digest(
            " ".join(map(str, ids)).encode()
        ),
        "comma_separated": digest(
            ",".join(map(str, ids)).encode()
        )
    }


def anchor_contract():

    # Confirm whether the existing alignment
    # helper returns token or block indices.

    probe = structural.make_anchor([
        (i, i + 1)
        for i in range(30)
    ])

    assert probe(0, 1) == 0

    observed = probe(16, 17)

    if observed == 16:

        return "token_index"

    if observed == 1:

        return "block_index"

    raise RuntimeError(
        f"Unknown original anchor contract: {observed}"
    )


def project_dependency(
    raw_edges, spans, nodes, contract
):

    anchor = structural.make_anchor(spans)

    projected = set()

    counts = Counter()

    def node(start, end):

        position = anchor(start, end)

        if position is None:
            return None

        position = int(position)

        if contract == "token_index":

            position //= BLOCK

        assert 0 <= position < nodes

        return position

    for a, b, c, d in raw_edges:

        counts["source_edges"] += 1

        left = node(a, b)
        right = node(c, d)

        if left is None or right is None:

            counts["unmapped_edges"] += 1
            continue

        if left == right:

            counts["same_node_edges"] += 1
            continue

        if abs(left - right) == 1:

            counts["sequential_overlap_edges"] += 1
            continue

        e = edge(left, right)

        if e in projected:

            counts["duplicate_projected_edges"] += 1

        else:

            counts["unique_nonlocal_edges"] += 1

        projected.add(e)

    assert counts["source_edges"] == sum(
        counts[field]
        for field in (
            "unmapped_edges",
            "same_node_edges",
            "sequential_overlap_edges",
            "duplicate_projected_edges",
            "unique_nonlocal_edges"
        )
    )

    result = sorted(projected)

    assert len(result) == counts[
        "unique_nonlocal_edges"
    ]

    validate_edges(result, nodes)

    return result, dict(counts)


def self_test():

    # Verify UTF-8 byte conversion.

    assert structural.byte_offsets(
        "aé中",
        [(0, 1), (1, 2), (2, 3)]
    ) == [(0, 1), (1, 3), (3, 6)]

    contract = anchor_contract()

    spans = [
        (i, i + 1)
        for i in range(90)
    ]

    # Two nonlocal relationships, a duplicate
    # projection, a sequential relation and
    # a same-node relation.

    dependencies = [
        (0, 1, 45, 46),
        (1, 2, 46, 47),
        (16, 17, 76, 77),
        (0, 1, 16, 17),
        (0, 1, 1, 2),
        (99, 100, 0, 1)
    ]

    result, stats = project_dependency(
        dependencies, spans, 6, contract
    )

    assert result == [(0, 3), (1, 5)]

    assert stats["source_edges"] == 6
    assert stats["unmapped_edges"] == 1
    assert stats["same_node_edges"] == 1
    assert stats["sequential_overlap_edges"] == 1
    assert stats["duplicate_projected_edges"] == 1
    assert stats["unique_nonlocal_edges"] == 2

    original = [(0, 3), (1, 5), (2, 6), (4, 7)]

    randomized, report = rewire(
        original, "fixture"
    )

    validate_edges(randomized, 8)

    assert degree(original) == degree(randomized)

    assert rewire(
        original, "fixture"
    ) == (randomized, report)

    print("[PASS] UTF-8 alignment self-test")

    print("[PASS] Dependency projection self-test")

    print("[PASS] Degree-preserving rewiring self-test")

    print("Original anchor contract:", contract)

    return contract


def load_verified_metadata():

    dependency_summary = load(
        DEPENDENCY / "summary.json"
    )

    bias = load(BIAS / "summary.json")

    path = (
        DEPENDENCY / "dependency_documents.jsonl.gz"
    )

    assert sha(path) == (
        dependency_summary["dependency_documents_sha256"]
    )

    assert sha(path) == (
        bias["dependency_archive_sha256"]
    )

    assert sha(
        graph.GRAPH / "summary.json"
    ) == bias["graph_cache_summary_sha256"]

    assert sha(
        pilot.CACHE / "summary.json"
    ) == bias["embedding_cache_summary_sha256"]

    dependencies = {}

    with gzip.open(
        path, "rt", encoding="utf-8"
    ) as f:

        for line in f:

            r = json.loads(line)

            key = (
                r["language"],
                r["source_sha256"]
            )

            assert key not in dependencies

            assert r["language"] in LANGUAGES

            assert r["role"] in (
                "train", "validation"
            )

            dependencies[key] = r

    assert len(dependencies) == 30114

    graphs = {}

    for filename, expected in bias[
        "graph_metadata_hashes"
    ].items():

        path = graph.GRAPH / filename

        assert sha(path) == expected

        for r in rows(path):

            if r["language"] not in LANGUAGES:
                continue

            key = (
                r["language"],
                r["source_sha256"]
            )

            assert key not in graphs

            graphs[key] = r

    assert set(graphs) == set(dependencies)

    print("[PASS] Original graph metadata verified")

    print("[PASS] All dependency source documents verified")

    return dependencies, graphs, bias


def pair_coverage(populations, outcomes):

    result = []

    for k in natural.REUSE:

        for role in ("train", "validation"):

            for language in LANGUAGES:

                c = Counter()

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

                    c["pairs"] += 1

                    a = left["usable"]
                    b = right["usable"]

                    if a and b:

                        c["both_usable"] += 1

                    elif a or b:

                        c["one_usable"] += 1

                    else:

                        c["neither_usable"] += 1

                    if (
                        left["changed"]
                        or right["changed"]
                    ):

                        c["rewiring_changes_either"] += 1

                    if (
                        left["adds_beyond_ast"]
                        or right["adds_beyond_ast"]
                    ):

                        c["dependency_adds_beyond_ast"] += 1

                    ac, wa = (
                        (right, left)
                        if r["label"]
                        else (left, right)
                    )

                    if ac["usable"] and not wa["usable"]:

                        c["accepted_only_usable"] += 1

                    if wa["usable"] and not ac["usable"]:

                        c["wrong_answer_only_usable"] += 1

                assert c["pairs"] > 0

                assert c["pairs"] == sum(
                    c[field]
                    for field in (
                        "both_usable",
                        "one_usable",
                        "neither_usable"
                    )
                )

                total = c["pairs"]

                row = {
                    "reuse_limit": k,
                    "language": language,
                    "role": role,
                    "pairs": total,
                    "both_usable": c["both_usable"],
                    "one_usable": c["one_usable"],
                    "neither_usable": c["neither_usable"],
                    "rewiring_changes_either":
                        c["rewiring_changes_either"],
                    "dependency_adds_beyond_ast":
                        c["dependency_adds_beyond_ast"],
                    "both_usable_fraction":
                        c["both_usable"] / total,
                    "either_usable_fraction":
                        (
                            c["both_usable"]
                            + c["one_usable"]
                        ) / total,
                    "coverage_only_accuracy": (
                        0.5
                        + (
                            c["accepted_only_usable"]
                            - c["wrong_answer_only_usable"]
                        ) / (2 * total)
                    )
                }

                result.append(row)

    assert len(result) == 24

    return result


def run(output):

    started = time.perf_counter()

    contract = self_test()

    dependencies, graphs, bias = (
        load_verified_metadata()
    )

    sources, roles = base.load_source_inventory()

    tokenizer = AutoTokenizer.from_pretrained(
        "microsoft/graphcodebert-base",
        use_fast=True,
        local_files_only=True
    )

    cache_summary = load(
        pilot.CACHE / "summary.json"
    )

    tokenizer_hash = digest(
        tokenizer.backend_tokenizer.to_str().encode()
    )

    assert tokenizer_hash == (
        cache_summary["tokenizer_backend_sha256"]
    )

    print("[PASS] Original tokenizer fingerprint verified")

    populations = natural.load_all()

    output.mkdir(
        parents=True, exist_ok=False
    )

    statistics = defaultdict(Counter)

    outcomes = {}

    hash_format = None

    archive = output / "dependency_graphs.jsonl.gz"

    with gzip.open(
        archive, "wt",
        encoding="utf-8",
        compresslevel=4
    ) as f:

        for i, key in enumerate(
            sorted(dependencies), 1
        ):

            language, source_sha = key

            d = dependencies[key]
            g = graphs[key]

            text = sources[source_sha]

            assert digest(text.encode()) == source_sha

            assert len(text.encode()) == (
                d["source_bytes"]
            )

            assert roles[source_sha] == (
                d["role"]
            ) == g["role"]

            encoded = tokenizer(
                text,
                add_special_tokens=False,
                truncation=False,
                return_offsets_mapping=True,
                return_attention_mask=False,
                return_token_type_ids=False
            )

            ids = encoded["input_ids"]

            expected = g["token_ids_sha256"]

            candidates = token_hash_candidates(ids)

            if hash_format is None:

                matches = [
                    name for name, value
                    in candidates.items()
                    if value == expected
                ]

                assert matches, (
                    "Original token hashing convention "
                    "not recognized; inspect cache source"
                )

                hash_format = matches[0]

                print(
                    "Verified token hash serialization:",
                    hash_format
                )

            assert candidates[hash_format] == expected

            assert len(ids) == g["content_tokens"]

            spans = structural.byte_offsets(
                text, encoded["offset_mapping"]
            )

            assert len(spans) == len(ids)

            nodes = (
                g["node_end"] - g["node_start"]
            )

            assert nodes == math.ceil(
                len(ids) / BLOCK
            )

            raw_edges = d.get("edges", [])

            original_count = d.get(
                "directed_nonself_edges", 0
            )

            assert len(raw_edges) == original_count

            if d["status"] not in (
                "nonempty", "empty"
            ):

                assert not raw_edges

            for a, b, c, e in raw_edges:

                assert (
                    0 <= a < b <= d["source_bytes"]
                )

                assert (
                    0 <= c < e <= d["source_bytes"]
                )

            projected, alignment = project_dependency(
                raw_edges, spans, nodes, contract
            )

            randomized, rewiring = rewire(
                projected, g["document_id"]
            )

            ast_edges = {
                tuple(e) for e in g["ast_edges"]
            }

            validate_edges(
                sorted(ast_edges), nodes
            )

            validate_edges(projected, nodes)
            validate_edges(randomized, nodes)

            assert len(projected) == len(randomized)

            assert degree(projected) == degree(randomized)

            combined = sorted(
                ast_edges | set(projected)
            )

            validate_edges(combined, nodes)

            overlap = len(
                ast_edges & set(projected)
            )

            record = {
                "document_id": g["document_id"],
                "source_sha256": source_sha,
                "language": language,
                "role": g["role"],
                "content_tokens": len(ids),
                "token_ids_sha256": expected,
                "node_start": g["node_start"],
                "node_end": g["node_end"],
                "node_count": nodes,
                "extraction_status": d["status"],
                "hdf_edges": projected,
                "rewired_hdf_edges": randomized,
                "ast_hdf_edges": combined,
                "ast_hdf_overlap_edges": overlap,
                "alignment": alignment,
                "rewiring": rewiring
            }

            f.write(
                json.dumps(
                    record, sort_keys=True
                ) + "\n"
            )

            s = statistics[
                (language, g["role"])
            ]

            s["documents"] += 1
            s["nodes"] += nodes
            s[d["status"]] += 1

            s["usable_hdf_documents"] += bool(
                projected
            )

            s["rewiring_changed_documents"] += (
                rewiring["changed_edges"] > 0
            )

            s["hdf_adds_beyond_ast_documents"] += (
                len(projected) > overlap
            )

            s["ast_edges"] += len(ast_edges)
            s["hdf_edges"] += len(projected)
            s["combined_edges"] += len(combined)
            s["ast_hdf_overlap_edges"] += overlap

            s["rewiring_changed_edges"] += (
                rewiring["changed_edges"]
            )

            s.update(alignment)

            outcomes[key] = {
                "usable": bool(projected),
                "changed": rewiring["changed_edges"] > 0,
                "adds_beyond_ast": len(projected) > overlap
            }

            if i % 1000 == 0:

                print(
                    f"Aligned {i}/{len(dependencies)} documents",
                    flush=True
                )

    assert len(outcomes) == 30114

    report_rows = []

    print("\n===== ALIGNED DEPENDENCY COVERAGE =====")

    for (language, role), s in sorted(
        statistics.items()
    ):

        original = s["source_edges"]

        hdf = s["hdf_edges"]

        assert hdf == s["unique_nonlocal_edges"]

        record = {
            "language": language,
            "role": role,
            **dict(s),
            "usable_document_fraction":
                s["usable_hdf_documents"] / s["documents"],
            "unmapped_source_edge_fraction":
                s["unmapped_edges"] / original
                if original else 0.0,
            "retained_nonlocal_edge_fraction":
                hdf / original
                if original else 0.0,
            "rewiring_changed_edge_fraction":
                s["rewiring_changed_edges"] / hdf
                if hdf else 0.0,
            "ast_hdf_overlap_fraction":
                s["ast_hdf_overlap_edges"] / hdf
                if hdf else 0.0
        }

        report_rows.append(record)

        print(
            f"{language:8s} {role:10s} "
            f"docs={s['documents']:5d} "
            f"usable={record['usable_document_fraction']:.4f} "
            f"HDF_edges={hdf:8d} "
            f"unmapped={record['unmapped_source_edge_fraction']:.4f} "
            f"retained={record['retained_nonlocal_edge_fraction']:.4f} "
            f"rewired={record['rewiring_changed_edge_fraction']:.4f} "
            f"AST_overlap={record['ast_hdf_overlap_fraction']:.4f}"
        )

    pairs = pair_coverage(
        populations, outcomes
    )

    print("\n===== PAIR COVERAGE: k=1 =====")

    for r in pairs:

        if r["reuse_limit"] != 1:
            continue

        print(
            f"{r['language']:8s} "
            f"{r['role']:10s} "
            f"pairs={r['pairs']:5d} "
            f"both_usable={r['both_usable']:5d} "
            f"either_fraction="
            f"{r['either_usable_fraction']:.4f} "
            f"rewiring_changes="
            f"{r['rewiring_changes_either']:5d} "
            f"coverage_only_accuracy="
            f"{r['coverage_only_accuracy']:.4f}"
        )

    total = Counter()

    for s in statistics.values():

        total.update(s)

    assert total["documents"] == 30114

    assert total["source_edges"] == sum(
        total[field]
        for field in (
            "unmapped_edges",
            "same_node_edges",
            "sequential_overlap_edges",
            "duplicate_projected_edges",
            "unique_nonlocal_edges"
        )
    )

    summary = {
        "purpose":
            "heuristic_dependency_edge_projection",
        "languages": list(LANGUAGES),
        "document_count": len(outcomes),
        "block_size": BLOCK,
        "anchor_contract": contract,
        "token_hash_serialization": hash_format,
        "tokenizer_backend_sha256": tokenizer_hash,
        "dependency_archive_sha256":
            bias["dependency_archive_sha256"],
        "graph_cache_summary_sha256":
            bias["graph_cache_summary_sha256"],
        "embedding_cache_summary_sha256":
            bias["embedding_cache_summary_sha256"],
        "bias_audit_sha256":
            sha(BIAS / "summary.json"),
        "alignment_script_sha256":
            sha(Path(structural.__file__)),
        "script_sha256": sha(Path(__file__)),
        "dependency_graphs_sha256": sha(archive),
        "document_coverage": report_rows,
        "pair_coverage": pairs,
        "totals": dict(total),
        "edge_direction_after_projection":
            "undirected",
        "sequential_edges_implicit": True,
        "node_features_recomputed": False,
        "all_documents_retained": True,
        "semantic_correctness_certified": False,
        "test_evaluated": False,
        "elapsed_seconds":
            time.perf_counter() - started
    }

    save(
        output / "summary.json",
        summary
    )

    print("\n===== GLOBAL ALIGNMENT TOTALS =====")

    print(json.dumps(
        dict(total), indent=2, sort_keys=True
    ))

    print("[PASS] All 30,114 document token hashes verified")
    print("[PASS] Exact original graph node boundaries retained")
    print("[PASS] All source edges accounted for")
    print("[PASS] Matched rewiring degrees verified")
    print("[PASS] Empty and failed extractions retained")
    print("[PASS] No contextual embeddings recomputed")
    print("[PASS] No held-out test evaluation")
    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output", type=Path, required=True
    )

    run(p.parse_args().output)
