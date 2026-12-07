"""Materialize the conservative script-free experimental cohort."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

REGIMES = (1, 2, 3, 5)
LANGUAGES = ("c", "cpp", "java", "javascript", "python", "ruby")
TARGETS = {"train": 0.64, "validation": 0.16, "test": 0.20}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write(handle, record):
    handle.write(
        json.dumps(record, sort_keys=True, ensure_ascii=False)
        + "\n"
    )


def balance(counts):
    total = sum(counts.values())
    if not total:
        return 1.0
    return max(
        abs(counts.get(role, 0) / total - target) / target
        for role, target in TARGETS.items()
    )


def self_test():
    assert balance({
        "train": 64, "validation": 16, "test": 20
    }) < 1e-12

    assert balance({
        "train": 60, "validation": 10, "test": 30
    }) > 0.10

    print("[PASS] Partition balance tests")


def build(source, inventory, output):

    s = load(source / "summary.json")

    assert s["pairs_per_regime"] == 41615
    assert s["balance_pass"]
    assert s["script_free_pairs_per_regime"] == 39050

    for name, expected in s["file_hashes"].items():
        assert sha(source / name) == expected, name

    assert sha(inventory) == (
        "48e65c09ece55915adb9b5f4e2d4528c8c"
        "2e20c43d22717899472c6688a2cb80"
    )

    groups = {}
    excluded = []

    for r in rows(source / "verified_groups.jsonl"):

        key = (r["problem_id"], r["language"])

        if r["script_bearing"]:
            excluded.append(key)
            continue

        assert key not in groups
        assert not r["inline_script_review"]

        assert max(
            r["max_code_tokens"],
            r["specification_tokens"]
        ) <= 8192

        groups[key] = r

    assert len(groups) == 7810
    assert len(excluded) == 513

    problems = {p for p, _ in groups}
    assert len(problems) == 2277

    owners = {}
    problem_roles = {}

    for (pid, lang), g in groups.items():

        roles = tuple(g["roles"])

        assert len(roles) == 5
        assert roles.count("test") == 1
        assert set(roles) <= set(TARGETS)

        assert problem_roles.setdefault(pid, roles) == roles

        for h in g["all_candidate_hashes"]:
            assert owners.setdefault(h, roles) == roles

    output.mkdir(parents=True, exist_ok=False)

    specs = {}
    spec_owners = {}

    for r in rows(inventory):

        pid = r["problem_id"]

        if pid not in problems:
            continue

        assert pid not in specs
        assert r["status"] == "candidate_text"
        assert set(r["flags"]) <= {"math_sup", "math_sub"}

        assert hashlib.sha256(
            r["text"].encode("utf-8")
        ).hexdigest() == r["text_sha256"]

        normalized = hashlib.sha256(
            " ".join(r["text"].split()).encode("utf-8")
        ).hexdigest()

        roles = problem_roles[pid]

        assert spec_owners.setdefault(
            normalized, roles
        ) == roles

        specs[pid] = {
            "problem_id": pid,
            "text": r["text"],
            "text_sha256": r["text_sha256"],
            "description_sha256": r["description_sha256"],
            "contains_japanese_kana":
                r["contains_japanese_kana"]
        }

    assert set(specs) == problems

    with (output / "specifications.jsonl").open("w") as f:
        for pid in sorted(specs):
            write(f, specs[pid])

    with (output / "groups.jsonl").open("w") as f:
        for key in sorted(groups):
            write(f, groups[key])

    (output / "excluded_script_groups.json").write_text(
        json.dumps(sorted(excluded), indent=2) + "\n"
    )

    reference = {}
    fold_reference = None
    all_labels = {}

    for k in REGIMES:

        seen = set()
        reuse = defaultdict(Counter)
        labels = Counter()

        folds = [
            defaultdict(Counter) for _ in range(5)
        ]

        with (output / f"pairs_k{k}.jsonl").open("w") as f:

            for p in rows(source / f"pairs_k{k}.jsonl"):

                key = (p["problem_id"], p["language"])

                if key not in groups:
                    continue

                g = groups[key]
                slot = (*key, p["slot"])

                assert slot not in seen
                assert 0 <= p["slot"] < 5
                seen.add(slot)

                assert p["reuse_limit"] == k
                assert p["fold_roles"] == g["roles"]
                assert p["component_id"] == g["component_id"]
                assert p["label"] in (0, 1)

                assert max(
                    p["left_tokens"],
                    p["right_tokens"]
                ) <= 8192

                assert {
                    p["left_sha256"], p["right_sha256"]
                } <= set(g["all_candidate_hashes"])

                accepted = (
                    p["left_id"] if p["label"] == 0
                    else p["right_id"]
                )

                wrong = (
                    p["right_id"] if p["label"] == 0
                    else p["left_id"]
                )

                assert accepted == p["accepted_id"]
                assert wrong == p["wrong_answer_id"]

                match = (wrong, p["label"])

                if k == 1:
                    reference[slot] = match
                else:
                    assert reference[slot] == match

                reuse[key][accepted] += 1
                labels[p["label"]] += 1

                for i, role in enumerate(p["fold_roles"]):
                    folds[i]["all"][role] += 1
                    folds[i][key[1]][role] += 1

                write(f, {
                    **p,
                    "specification_sha256":
                        specs[key[0]]["text_sha256"]
                })

        assert len(seen) == 39050
        assert seen == set(reference)
        assert set(reuse) == set(groups)

        for c in reuse.values():
            assert sum(c.values()) == 5
            assert max(c.values()) == k

        all_labels[str(k)] = dict(labels)

        if fold_reference is None:
            fold_reference = folds
        else:
            assert folds == fold_reference

        print(f"[PASS] k={k}: 39,050 matched pairs")

    assert all(
        v == all_labels["1"] for v in all_labels.values()
    )

    per_language = Counter(lang for _, lang in groups)
    assert set(per_language) == set(LANGUAGES)

    deviations = {
        lang: max(balance(f[lang]) for f in fold_reference)
        for lang in ("all", *LANGUAGES)
    }

    for lang in ("all", *LANGUAGES):

        expected = (
            39050 if lang == "all"
            else 5 * per_language[lang]
        )

        assert sum(
            f[lang]["test"] for f in fold_reference
        ) == expected

        for f in fold_reference:
            assert sum(f[lang].values()) == expected

    passed = all(v <= 0.10 for v in deviations.values())

    report = {
        "dataset_version": "1.0.0",
        "population": "script_free_structurally_verified",
        "source_summary_sha256": sha(source / "summary.json"),
        "specification_inventory_sha256": sha(inventory),
        "groups": len(groups),
        "problems": len(problems),
        "pairs_per_regime": 39050,
        "excluded_script_groups": len(excluded),
        "per_language_groups": dict(per_language),
        "label_counts": all_labels,
        "per_fold_pair_counts": [
            {k: dict(v) for k, v in f.items()}
            for f in fold_reference
        ],
        "maximum_relative_balance_deviation": deviations,
        "balance_pass": passed,
        "jaccard_threshold": 0.90,
        "maximum_input_tokens_with_specials": 8192,
        "exact_code_split_pass": True,
        "normalized_specification_split_pass": True,
        "split_assignments_changed": False,
        "semantic_certification": False,
        "development_pilot_allowed": passed,
        "full_experiment_protocol_frozen": False,
        "file_hashes": {
            p.name: sha(p)
            for p in sorted(output.iterdir())
            if p.is_file()
        }
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps(report, indent=2))

    print("[PASS] Source and specification checksums verified")
    print("[PASS] Identical matched populations")
    print("[PASS] All six languages retained")
    print("[PASS] Existing split assignments preserved")

    if not passed:
        raise SystemExit(
            "[REVIEW] Filtered fold balance failed; pilot blocked"
        )

    print("[PASS] Primary cohort balance")
    print("[PASS] Versioned dataset materialized")


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--source", type=Path)
    p.add_argument("--inventory", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")

    a = p.parse_args()

    if a.self_test:
        self_test()
    else:
        if not all((a.source, a.inventory, a.output)):
            p.error("All paths required")
        build(a.source, a.inventory, a.output)
