"""Build a deterministic, provisional CodeNet candidate pool."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

VERSION = "1.0.0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rank(seed, problem, language, status, sid):
    return sha(json.dumps(
        [seed, problem, language, status, sid],
        separators=(",", ":")
    ).encode("utf-8"))


def select(rows, root, problem, language,
           status, seed, limit, seen_hashes):

    selected = []
    rejected = Counter()

    ordered = sorted(rows, key=lambda r: (
        rank(seed, problem, language,
             status, r["submission_id"]),
        r["submission_id"]
    ))

    for r in ordered:
        sid, raw_lang, ext = (
            r[k] for k in
            ("submission_id", "language", "filename_ext")
        )

        if not all(
            x and Path(x).name == x and x not in (".", "..")
            for x in (problem, raw_lang, sid, ext)
        ):
            raise ValueError("Invalid source path component")

        rel = Path(problem) / raw_lang / (sid + "." + ext)

        try:
            raw = (root / rel).read_bytes()
        except FileNotFoundError:
            rejected["missing_source"] += 1
            continue

        try:
            code = raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            rejected["invalid_utf8"] += 1
            continue

        if not code:
            rejected["empty_source"] += 1
            continue

        h = sha(code.encode("utf-8"))

        if h in seen_hashes:
            rejected["repeated_selected_code"] += 1
            continue

        seen_hashes.add(h)

        selected.append(dict(
            submission_id=sid,
            language=language,
            metadata_language=raw_lang,
            status=status,
            source_path=rel.as_posix(),
            raw_sha256=sha(raw),
            code_sha256=h,
            source_bytes=len(raw),
            source_chars=len(code)
        ))

        if len(selected) == limit:
            break

    return selected, dict(rejected)


def build(manifests, metadata, sources, output, seed, limit):

    groups = defaultdict(lambda: defaultdict(set))
    input_hashes = {}
    counts = Counter()

    for p in sorted(manifests.glob("pairs_codenet_*.json")):
        raw = p.read_bytes()
        input_hashes[p.name] = sha(raw)

        for r in json.loads(raw):
            pid = r["problem_id"]
            lang = p.stem.removeprefix("pairs_codenet_")
            counts[lang] += 1

            for field in ("correct_sub_id", "buggy_sub_id"):
                groups[pid][lang].add(r[field])

    if not groups:
        raise ValueError("No legacy groups found")

    output.mkdir(parents=True, exist_ok=False)

    stats = defaultdict(Counter)
    metadata_hashes = {}

    with (output / "candidate_pool.jsonl").open(
        "w", encoding="utf-8"
    ) as out:

        for i, (pid, langs) in enumerate(sorted(groups.items()), 1):

            p = metadata / (pid + ".csv")
            raw = p.read_bytes()
            metadata_hashes[p.name] = sha(raw)

            reader = csv.DictReader(
                io.StringIO(raw.decode("utf-8-sig"), newline="")
            )

            required = {
                "submission_id", "language",
                "status", "filename_ext"
            }

            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Missing metadata columns: " + pid)

            by_id = {}
            by_language = defaultdict(list)

            for row in reader:

                row = {
                    k: (v or "").strip()
                    for k, v in row.items()
                    if k in required
                }

                if row["status"] not in ("Accepted", "Wrong Answer"):
                    continue

                sid = row["submission_id"]

                if sid in by_id:
                    raise ValueError(
                        "Duplicate submission ID: " + pid + "/" + sid
                    )

                by_id[sid] = row
                by_language[row["language"]].append(row)

            aliases = {}

            for lang, ids in sorted(langs.items()):

                missing = ids - by_id.keys()

                if missing:
                    raise ValueError(
                        f"Missing legacy metadata: "
                        f"{pid}/{lang}: {len(missing)}"
                    )

                aliases[lang] = {
                    by_id[sid]["language"] for sid in ids
                }

            for lang, names in aliases.items():

                if any(
                    names & other
                    for l, other in aliases.items()
                    if l != lang
                ):
                    raise ValueError(
                        "Overlapping language mapping: " + pid
                    )

                rows = [
                    r for name in sorted(names)
                    for r in by_language[name]
                ]

                ac_rows = [
                    r for r in rows if r["status"] == "Accepted"
                ]

                wa_rows = [
                    r for r in rows if r["status"] == "Wrong Answer"
                ]

                seen = set()

                ac, ar = select(
                    ac_rows, sources, pid, lang,
                    "Accepted", seed, limit, seen
                )

                wa, wr = select(
                    wa_rows, sources, pid, lang,
                    "Wrong Answer", seed, limit, seen
                )

                full = len(ac) == len(wa) == limit

                record = dict(
                    problem_id=pid,
                    language=lang,
                    metadata_languages=sorted(names),
                    metadata_ac_count=len(ac_rows),
                    metadata_wa_count=len(wa_rows),
                    accepted=ac,
                    wrong_answer=wa,
                    ac_scan_rejections=ar,
                    wa_scan_rejections=wr,
                    full_pool=full
                )

                out.write(
                    json.dumps(record, sort_keys=True) + "\n"
                )

                s = stats[lang]
                s["groups"] += 1
                s["full_pool_groups"] += full
                s["selected_ac"] += len(ac)
                s["selected_wa"] += len(wa)
                s["insufficient_ac"] += len(ac) < limit
                s["insufficient_wa"] += len(wa) < limit

            if i % 250 == 0:
                print(
                    f"Checked {i}/{len(groups)} problems",
                    flush=True
                )

    summary = dict(
        version=VERSION,
        sampling_seed=seed,
        pool_size_per_verdict=limit,
        legacy_pairs=sum(counts.values()),
        problems=len(groups),
        group_count=sum(len(v) for v in groups.values()),
        per_language={
            k: dict(v) for k, v in sorted(stats.items())
        },
        manifest_sha256=input_hashes,
        metadata_sha256=metadata_hashes,
        candidate_pool_sha256=sha(
            (output / "candidate_pool.jsonl").read_bytes()
        ),
        source_policy=(
            "Strict UTF-8, stripped text hash; "
            "distinct selected code within group"
        ),
        scope=(
            "Legacy problem-language groups and metadata "
            "language labels observed in their legacy submissions"
        ),
        status="provisional_pool_not_training_ready"
    )

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )

    print(json.dumps({
        k: v for k, v in summary.items()
        if k not in ("manifest_sha256", "metadata_sha256")
    }, indent=2))


if __name__ == "__main__":

    p = argparse.ArgumentParser(description=__doc__)

    for name in ("manifests", "metadata", "sources", "output"):
        p.add_argument("--" + name, type=Path, required=True)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=5)

    a = p.parse_args()

    if a.limit < 1:
        p.error("--limit must be positive")

    build(**vars(a))
