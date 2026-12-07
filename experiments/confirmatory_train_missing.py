"""Complete only missing seeds under the frozen protocol."""
import os as _pairwise_os

import hashlib
import json
import shutil
import sys
import time

from pathlib import Path

import torch

AUDIT = Path(_pairwise_os.environ['PAIRWISE_AUDIT_ROOT'])

ROOT = AUDIT/"confirmatory_protocol_v1"
RUN = ROOT/"missing_seed_training"

PROTOCOL = json.loads(
    (ROOT/"protocol.json").read_text()
)

COHORT = Path(PROTOCOL["primary_cohort"])

SEEDS = (42, 123, 456)

MODELS = (
    "M1",
    "Random-M1",
    "XTrue",
    "XPerm",
    "G-AST",
    "G-Rewire",
    "G-Seq",
    "CodeRanker-Binary"
)

RANDOM_ROOT = (
    AUDIT/"random_encoder_control_20261205_131756"
)

CODERANKER_ROOT = (
    AUDIT/"coderanker_binary_pilot_20261206_173427"
)

torch.set_num_threads(4)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def load(path):

    return json.loads(
        Path(path).read_text()
    )


def save(path, obj):

    path = Path(path)

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    tmp = path.with_suffix(
        path.suffix+".tmp"
    )

    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            sort_keys=True,
            allow_nan=False
        )+"\n"
    )

    tmp.replace(path)


def rows(path):

    with Path(path).open() as f:

        for line in f:

            if line.strip():
                yield json.loads(line)


def verify_protocol():

    assert PROTOCOL["status"] == "frozen"

    assert PROTOCOL["training_seeds"] == list(SEEDS)

    assert sha(COHORT/"pairs_k1.jsonl") == (
        PROTOCOL["cohort_sha256"]
    )

    for name, digest in PROTOCOL[
        "exploratory_script_sha256"
    ].items():

        assert sha(
            Path("experiments")/name
        ) == digest, name

    assert sha(
        AUDIT/"scratch_graph_sweep_v1/summary.json"
    ) == PROTOCOL["scratch_summary_sha256"]

    print(
        "[PASS] Frozen protocol and original scripts",
        flush=True
    )


def validation_population():

    expected = {}

    for record in rows(COHORT/"pairs_k1.jsonl"):

        if record["fold_roles"][0] == "validation":

            expected[record["pair_id"]] = int(
                record["label"]
            )

    assert len(expected) == 6250

    return expected


def verify_checkpoint(checkpoint, model, seed):

    checkpoint = Path(checkpoint)

    assert checkpoint.is_file()

    summary_path = (
        checkpoint.parent/"summary.json"
    )

    summary = load(summary_path)

    recorded_seed = summary.get(
        "seed",
        summary.get(
            "training_seed",
            summary.get("config", {}).get("seed")
        )
    )

    assert recorded_seed == seed, (
        model, seed, recorded_seed
    )

    predictions = (
        checkpoint.parent/
        "validation_predictions.jsonl"
    )

    assert predictions.is_file(), predictions

    expected = validation_population()

    observed = {}

    for row in rows(predictions):

        pid = row["pair_id"]

        assert pid not in observed, pid

        assert pid in expected, pid

        if "role" in row:
            assert row["role"] == "validation"

        assert int(row["label"]) == expected[pid]

        observed[pid] = int(row["label"])

    assert observed == expected, (
        model, seed, len(observed)
    )

    return {
        "model": model,
        "seed": seed,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "summary": str(summary_path),
        "summary_sha256": sha(summary_path),
        "validation_predictions": str(predictions),
        "validation_predictions_sha256":
            sha(predictions),
        "validation_pairs": len(observed),
        "best_epoch": summary.get("best_epoch"),
        "held_out_test_evaluated": False
    }


def stage_existing_cache(source, destination):

    assert source.is_dir()

    destination.mkdir(
        parents=True, exist_ok=False
    )

    excluded = {
        "models",
        "logs",
        "results",
        "predictions",
        "comparisons",
        "best_model.pt",
        "validation_predictions.jsonl",
        "result_checksums.txt"
    }

    for item in source.iterdir():

        if item.name in excluded:
            continue

        target = destination/item.name

        if item.is_dir():

            target.symlink_to(
                item.resolve(),
                target_is_directory=True
            )

        elif item.stat().st_size > 16*1024**2:

            target.symlink_to(item.resolve())

        else:

            shutil.copy2(item, target)

    print(
        "[PASS] Existing cache staged:",
        destination,
        flush=True
    )


def train_one(model, seed):

    assert model in MODELS
    assert seed in (123, 456)

    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1

    verify_protocol()

    directory = (
        RUN/"runs"/f"seed_{seed}"/model
    )

    marker = directory/"completed.json"

    if marker.exists():

        previous = load(marker)

        current = verify_checkpoint(
            previous["checkpoint"],
            model, seed
        )

        assert current == previous

        print(
            "[REUSE]", model, seed, flush=True
        )

        return

    if directory.exists():

        archive = directory.with_name(
            directory.name+
            ".incomplete_"+
            str(time.time_ns())
        )

        directory.rename(archive)

        print(
            "Preserved incomplete attempt:",
            archive,
            flush=True
        )

    directory.mkdir(
        parents=True, exist_ok=False
    )

    import train_pairwise_pilot as pilot

    pilot.SEED = seed

    device = torch.device("cuda:0")

    print(
        "\n===== TRAINING",
        model,
        "SEED", seed,
        "=====",
        flush=True
    )

    if model == "M1":

        data = pilot.load_data(device)

        pilot.train(
            "M1",
            directory,
            device,
            data
        )

    elif model == "Random-M1":

        import random_encoder_control as random_control

        assert random_control.ENCODER_SEED == 2026

        stage = directory/"random_cache"

        stage_existing_cache(
            RANDOM_ROOT,
            stage
        )

        random_control.pilot.SEED = seed

        random_control.train(
            stage,
            "R-M1"
        )

    elif model in ("XTrue", "XPerm"):

        import train_cross_attention_pilot as cross

        cross.pilot.SEED = seed

        cross.run(
            model,
            directory
        )

    elif model in (
        "G-AST",
        "G-Rewire",
        "G-Seq"
    ):

        import train_structural_pilot as structural

        structural.pilot.SEED = seed

        structural.train(
            [model],
            directory
        )

    elif model == "CodeRanker-Binary":

        import train_coderanker_binary as coderanker

        coderanker.SEEDS = list(SEEDS)

        stage = directory/"coderanker_cache"

        stage_existing_cache(
            CODERANKER_ROOT,
            stage
        )

        coderanker.train(
            stage,
            seed
        )

    assert pilot.SEED == seed

    checkpoints = sorted(
        directory.rglob("best_model.pt")
    )

    assert len(checkpoints) == 1, (
        model, seed,
        [str(p) for p in checkpoints]
    )

    record = verify_checkpoint(
        checkpoints[0],
        model,
        seed
    )

    save(marker, record)

    print(
        "[PASS] Completed",
        model,
        seed,
        flush=True
    )

    print(
        json.dumps(record, indent=2),
        flush=True
    )


def lock_all():

    verify_protocol()

    inventory = load(
        ROOT/"existing_checkpoint_inventory.json"
    )

    known = {
        r["checkpoint"]: r["checkpoint_sha256"]
        for r in inventory
    }

    pairwise = (
        AUDIT/
        "neural_comparison_pilot_20261204_165132"
    )

    cross = (
        AUDIT/
        "cross_attention_pilot_20261205_131151"
    )

    structural = (
        AUDIT/
        "structural_training_pilot_20261205_194037"
    )

    originals = {
        ("M1", 42):
            pairwise/"M1/best_model.pt",
        ("Random-M1", 42):
            RANDOM_ROOT/"models/R-M1/best_model.pt",
        ("XTrue", 42):
            cross/"XTrue/best_model.pt",
        ("XPerm", 42):
            cross/"XPerm/best_model.pt",
        ("G-AST", 42):
            structural/"G-AST/best_model.pt",
        ("G-Rewire", 42):
            structural/"G-Rewire/best_model.pt",
        ("G-Seq", 42):
            structural/"G-Seq/best_model.pt"
    }

    for seed in (42, 123):

        originals[
            ("CodeRanker-Binary", seed)
        ] = (
            CODERANKER_ROOT/"models"/
            f"seed_{seed}"/"best_model.pt"
        )

    selected = []

    for model in MODELS:

        for seed in SEEDS:

            key = (model, seed)

            if key in originals:

                checkpoint = originals[key]

                assert sha(checkpoint) == known[
                    str(checkpoint)
                ]

                record = verify_checkpoint(
                    checkpoint, model, seed
                )

                record["origin"] = (
                    "existing_development_checkpoint"
                )

            else:

                marker = (
                    RUN/"runs"/
                    f"seed_{seed}"/model/
                    "completed.json"
                )

                prior = load(marker)

                record = verify_checkpoint(
                    prior["checkpoint"],
                    model, seed
                )

                assert record == prior

                record["origin"] = (
                    "missing_seed_completion"
                )

            selected.append(record)

            print(
                "[PASS] Locked", model, seed
            )

    assert len(selected) == 24

    scratch = load(
        ROOT/"scratch_checkpoint_lock.json"
    )

    assert len(scratch) == 6

    scratch_ids = set()

    for record in scratch:

        checkpoint = Path(record["checkpoint"])

        assert sha(checkpoint) == record[
            "checkpoint_sha256"
        ]

        summary_path = (
            checkpoint.parent/"summary.json"
        )

        assert sha(summary_path) == record[
            "summary_sha256"
        ]

        summary = load(summary_path)

        for name, digest in summary["files"].items():

            assert sha(
                checkpoint.parent/name
            ) == digest

        expected = {
            row["pair_id"]: int(row["label"])
            for row in rows(COHORT/"pairs_k1.jsonl")
            if (
                row["fold_roles"][0] == "validation"
                and row["language"] == record["language"]
            )
        }

        prediction_path = (
            checkpoint.parent/
            "validation_predictions.jsonl"
        )

        actual = {}

        for row in rows(prediction_path):

            pid = row["pair_id"]

            assert pid not in actual

            assert row["role"] == "validation"

            actual[pid] = int(row["label"])

        assert expected == actual

        scratch_ids.add((
            record["language"],
            record["seed"]
        ))

        selected.append({
            **record,
            "origin": "completed_scratch_graph_sweep",
            "validation_predictions": str(prediction_path),
            "validation_predictions_sha256":
                sha(prediction_path),
            "validation_pairs": len(actual),
            "held_out_test_evaluated": False
        })

    assert scratch_ids == {
        (language, seed)
        for language in ("python", "java")
        for seed in SEEDS
    }

    assert len(selected) == 30

    assert len({
        r["checkpoint"] for r in selected
    }) == 30

    result = {
        "protocol_sha256":
            sha(ROOT/"protocol.json"),
        "checkpoint_count": len(selected),
        "reused_checkpoint_count": 15,
        "new_checkpoint_count": 15,
        "checkpoints": selected,
        "all_validation_populations_verified": True,
        "held_out_test_evaluated": False,
        "status": "checkpoints_frozen"
    }

    output = ROOT/"final_checkpoint_lock.json"

    if output.exists():
        assert load(output) == result
    else:
        save(output, result)

    print("\n===== FINAL CHECKPOINT LOCK =====")

    print("Selected checkpoints: 30")
    print("Reused checkpoints: 15")
    print("Newly trained checkpoints: 15")
    print("Held-out test evaluated: False")

    print("SHA256:", sha(output))

    print(
        "[PASS] All 30 neural checkpoints frozen"
    )


if __name__ == "__main__":

    action = sys.argv[1]

    if action == "train":

        train_one(
            sys.argv[2],
            int(sys.argv[3])
        )

    elif action == "lock":

        lock_all()

    else:

        raise ValueError(action)

