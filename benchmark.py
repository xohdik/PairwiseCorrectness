"""Check the study tables, replay Table 2, or audit program reuse in a CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify():
    entries = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    if not entries:
        raise ValueError("Empty file inventory")
    for entry in entries:
        expected, name = entry.split("  ", 1)
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}. Use a clean checkout.")
    print(f"PASS  {len(entries)} tracked file checksums", flush=True)
    subprocess.run([sys.executable, str(ROOT / "reproduction/check_reported_scores.py")],
                   cwd=ROOT, check=True)


def audit(path):
    """Count exposed target pairs against each relevant source partition."""
    rows = {"train": [], "validation": [], "test": []}
    fields = {"split", "problem_id", "left_hash", "right_hash", "label"}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        if not fields.issubset(names) or len(names) != len(set(names)):
            raise ValueError("Use unique headers including " + ", ".join(sorted(fields)))
        for row in reader:
            if None in row or any(not (row[k] or "").strip() for k in fields):
                raise ValueError(f"Missing or extra data at line {reader.line_num}")
            split, problem, left, right, label = (
                row[key].strip() for key in
                ("split", "problem_id", "left_hash", "right_hash", "label"))
            if split not in rows or label not in {"0", "1"} or left == right:
                raise ValueError(f"Invalid split, label or identical programs at line {reader.line_num}")
            accepted, wrong = (left, right) if label == "0" else (right, left)
            rows[split].append((problem, accepted, wrong))
    if not rows["train"] or not rows["test"]:
        raise ValueError("Include at least one train and one test pair")

    def compare(source, target):
        programs = {code for _, a, b in source for code in (a, b)}
        pairs = {frozenset((a, b)) for _, a, b in source}
        problems = {p for p, _, _ in source}
        counts = dict(target_pairs=len(target), problem_seen=0, accepted_seen=0,
                      wrong_seen=0, either_seen=0, both_seen=0, pair_seen=0)
        for problem, a, b in target:
            x, y = a in programs, b in programs
            counts["problem_seen"] += problem in problems
            counts["accepted_seen"] += x
            counts["wrong_seen"] += y
            counts["either_seen"] += x or y
            counts["both_seen"] += x and y
            counts["pair_seen"] += frozenset((a, b)) in pairs
        return counts

    result = {"train_to_test": compare(rows["train"], rows["test"])}
    if rows["validation"]:
        result["train_to_validation"] = compare(rows["train"], rows["validation"])
        result["train_validation_to_test"] = compare(rows["train"] + rows["validation"], rows["test"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="verify repository files and summary tables (default)")
    split = commands.add_parser("audit", help="count exact program overlap across splits")
    split.add_argument("csv", type=Path)
    split.add_argument("--strict", action="store_true", help="exit 1 for any program overlap")
    replay = commands.add_parser("replay", help="recompute Table 2 with NumPy")
    replay.add_argument("counts", nargs="?", type=Path, help="optional component counts file")
    try:
        args = parser.parse_args()
        if args.command == "audit":
            results = audit(args.csv)
            print(json.dumps(results, indent=2))
            return int(args.strict and any(row["either_seen"] for row in results.values()))
        if args.command == "replay":
            command = [sys.executable, str(ROOT / "reproduction/table2.py")]
            return subprocess.call(command + ([str(args.counts)] if args.counts else []))
        verify()
        return 0
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
