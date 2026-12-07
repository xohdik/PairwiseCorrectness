"""Prepare problem-level sample semantics review."""
import os as _pairwise_os

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path


AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

CALIBRATION = (
    AUDIT / "execution_calibration_20261206_001558"
)

PATTERNS = {
    "floating_point": (
        r"\bfloating.point\b|"
        r"\babsolute error\b|"
        r"\brelative error\b|"
        r"\bdecimal places\b|"
        r"\bprecision\b|"
        r"\btolerance\b"
    ),
    "multiple_valid_outputs": (
        r"\bany valid\b|"
        r"\bany correct\b|"
        r"\bany solution\b|"
        r"\bany of them\b|"
        r"\bany order\b|"
        r"\bmultiple solutions\b|"
        r"\bmore than one solution\b"
    ),
    "interactive": (
        r"\binteractive problem\b|"
        r"\binteractive judge\b|"
        r"\bflush\b|"
        r"\binteractor\b"
    ),
    "special_judge": (
        r"\bspecial judge\b|"
        r"\boutput checker\b|"
        r"\bcustom checker\b"
    ),
    "format_sensitive": (
        r"\bcase.sensitive\b|"
        r"\bblank lines?\b|"
        r"\btrailing spaces?\b|"
        r"\bleading spaces?\b|"
        r"\bexactly one space\b"
    ),
    "external_file_io": (
        r"\binput file\b|"
        r"\boutput file\b|"
        r"\bfile named\b"
    )
}


def digest(data):

    return hashlib.sha256(data).hexdigest()


def sha(path):

    return digest(path.read_bytes())


def load(path):

    return json.loads(path.read_text())


def save(path, obj):

    path.write_text(
        json.dumps(
            obj, indent=2, sort_keys=True,
            ensure_ascii=False
        ) + "\n",
        encoding="utf-8"
    )


class DescriptionParser(HTMLParser):

    BLOCKS = {
        "p", "div", "section", "article",
        "h1", "h2", "h3", "h4", "li",
        "br", "pre", "table", "tr"
    }

    def __init__(self):

        super().__init__(convert_charrefs=True)

        self.parts = []
        self.hidden = 0
        self.media = Counter()

    def handle_starttag(self, tag, attrs):

        if tag in ("script", "style"):

            self.hidden += 1
            return

        if self.hidden:
            return

        if tag in self.BLOCKS:

            self.parts.append("\n")

        if tag in (
            "img", "object", "svg", "iframe"
        ):

            self.media[tag] += 1

            self.parts.append(
                f"\n[NON-TEXT CONTENT: {tag}]\n"
            )

    def handle_endtag(self, tag):

        if tag in ("script", "style"):

            self.hidden = max(0, self.hidden - 1)
            return

        if not self.hidden and tag in self.BLOCKS:

            self.parts.append("\n")

    def handle_data(self, data):

        if not self.hidden:

            self.parts.append(data)

    def text(self):

        result = "".join(self.parts)

        return re.sub(
            r"\n{3,}", "\n\n", result
        ).strip()


def normalize(text):

    return " ".join(text.split())


def find_contexts(text, pattern):

    found = []

    for match in re.finditer(
        pattern, text, flags=re.IGNORECASE
    ):

        start = max(0, match.start() - 100)
        end = min(len(text), match.end() + 140)

        found.append({
            "matched_text": match.group(),
            "context": normalize(
                text[start:end]
            )
        })

    return found[:10]


def run(output):

    calibration = load(
        CALIBRATION / "summary.json"
    )

    reference_path = (
        CALIBRATION / "private_reference"
        / "references.json"
    )

    assert sha(reference_path) == (
        calibration["private_reference_sha256"]
    )

    assert sha(
        CALIBRATION / "worker_bundle.tar.gz"
    ) == calibration["worker_bundle_sha256"]

    assert calibration["selected_pairs"] == 60
    assert calibration["selected_programs"] == 120

    assert calibration["selection_partition"] == "train"

    assert calibration["validation_used"] is False

    assert calibration["test_evaluated"] is False

    references = load(reference_path)

    review_root = (
        CALIBRATION / "sample_review"
    )

    manifest = load(
        review_root / "review_manifest.json"
    )

    assert len(manifest) == 58

    problems = {}

    for r in references:

        assert r["role"] == "train"

        pid = r["problem_id"]

        problems.setdefault(pid, []).append(
            r["language"]
        )

    assert set(problems) == set(manifest)

    output.mkdir(
        parents=True, exist_ok=False
    )

    rows = []
    flags_total = Counter()

    report = [
        "# Calibration sample semantics review",
        "",
        "Training partition only.",
        "Automatic flags are diagnostic.",
        "No problem is automatically approved.",
        ""
    ]

    for pid, record in sorted(
        manifest.items()
    ):

        directory = review_root / pid

        inp = (
            directory / "input.txt"
        ).read_bytes()

        expected = (
            directory / "expected.txt"
        ).read_bytes()

        assert digest(inp) == (
            record["input_sha256"]
        )

        assert digest(expected) == (
            record["expected_output_sha256"]
        )

        input_text = inp.decode(
            "utf-8", errors="strict"
        )

        expected_text = expected.decode(
            "utf-8", errors="strict"
        )

        description = (
            directory / "description.html.txt"
        )

        flags = {}
        text = ""
        media = {}

        if description.is_file():

            assert sha(description) == (
                record["description_sha256"]
            )

            parser = DescriptionParser()

            parser.feed(
                description.read_text(
                    encoding="utf-8",
                    errors="strict"
                )
            )

            text = parser.text()

            media = dict(parser.media)

            for name, pattern in PATTERNS.items():

                contexts = find_contexts(
                    text, pattern
                )

                if contexts:

                    flags[name] = contexts

            if media:

                flags["nontext_content"] = media

        else:

            flags["missing_description"] = True

        # Text occurrence is only a provenance hint.
        # It does not establish correct sample pairing.

        normalized_description = normalize(text)

        input_present = (
            normalize(input_text)
            in normalized_description
        )

        output_present = (
            normalize(expected_text)
            in normalized_description
        )

        if not input_present:

            flags[
                "sample_input_not_located"
            ] = True

        if not output_present:

            flags[
                "sample_output_not_located"
            ] = True

        flags_total.update(flags.keys())

        row = {
            "problem_id": pid,
            "languages": sorted(
                set(problems[pid])
            ),
            "calibration_pairs":
                len(problems[pid]),
            "flags": flags,
            "description_sha256":
                record["description_sha256"],
            "input_sha256":
                record["input_sha256"],
            "expected_output_sha256":
                record["expected_output_sha256"],
            "sample_input_found_in_text":
                input_present,
            "sample_output_found_in_text":
                output_present,
            "sample_validity": "pending_review",
            "comparison_policy": "pending_review",
            "review_notes": ""
        }

        rows.append(row)

        report.extend([
            "---",
            "",
            f"## {pid}",
            "",
            "Languages: "
            + ", ".join(row["languages"]),
            "",
            "Automatic flags: "
            + (
                ", ".join(flags)
                if flags else "none detected"
            ),
            "",
            "### Sample input",
            "```text",
            input_text,
            "```",
            "",
            "### Expected output",
            "```text",
            expected_text,
            "```",
            "",
            "### Problem description",
            "",
            text or "[Description unavailable]",
            ""
        ])

        print(
            f"{pid:8s} "
            f"pairs={len(problems[pid])} "
            f"flags={','.join(flags) or 'none'}"
        )

    assert len(rows) == 58

    assert sum(
        r["calibration_pairs"]
        for r in rows
    ) == 60

    save(
        output / "sample_semantics.json",
        rows
    )

    with (
        output / "review_decisions.tsv"
    ).open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.writer(
            f, delimiter="\t"
        )

        writer.writerow([
            "problem_id",
            "languages",
            "automatic_flags",
            "sample_validity",
            "comparison_policy",
            "absolute_tolerance",
            "relative_tolerance",
            "review_notes"
        ])

        for r in rows:

            writer.writerow([
                r["problem_id"],
                ",".join(r["languages"]),
                ",".join(r["flags"]),
                "pending_review",
                "pending_review",
                "",
                "",
                ""
            ])

    report_path = (
        output / "sample_review_report.md"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    summary = {
        "problems": len(rows),
        "calibration_pairs": 60,
        "flagged_problems": sum(
            bool(r["flags"]) for r in rows
        ),
        "unflagged_problems": sum(
            not r["flags"] for r in rows
        ),
        "flag_counts": dict(flags_total),
        "automatically_approved": 0,
        "pending_review": 58,
        "sample_review_report_sha256":
            sha(report_path),
        "dataset_programs_executed": 0,
        "validation_used": False,
        "test_evaluated": False
    }

    save(
        output / "summary.json",
        summary
    )

    print("\n===== SAMPLE SEMANTICS SUMMARY =====")

    print(json.dumps(
        summary, indent=2
    ))

    print("[PASS] All 58 problem records verified")
    print("[PASS] Sample fingerprints verified")
    print("[PASS] All 60 calibration pairs reconciled")
    print("[PASS] No automatic semantic approvals")
    print("[PASS] No dataset programs executed")

    print("Output:", output)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--output",
        type=Path,
        required=True
    )

    run(p.parse_args().output)
