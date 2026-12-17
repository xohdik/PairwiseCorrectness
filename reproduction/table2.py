"""Recompute the matched solution comparisons from paired component counts."""
import argparse
import bz2
import csv
import gzip
import json
import math
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise SystemExit("Install NumPy first with python -m pip install numpy")

DATA = Path(__file__).resolve().parents[1] / "results/solution_reuse"
MODELS = ("TF-IDF", "M1", "XTrue", "G-AST", "G-Seq")
LIMITS = (2, 3, 5)
ALTERNATIVES = ("nearest", "draw17", "draw97")
ARMS = ("exact",) + ALTERNATIVES
COLUMNS = ("delta_pp", "lo95_pp", "hi95_pp")


def seeds(model):
    return (42,) if model == "TF-IDF" else (42, 123, 456)


def load_counts(path):
    opener = {".bz2": bz2.open, ".gz": gzip.open}.get(path.suffix, open)
    with opener(path, "rt", encoding="utf-8") as file:
        data = json.load(file)
    expected = {f"{m}/{s}/k{k}/{a}" for k in LIMITS for m in MODELS
                for s in seeds(m) for a in ARMS}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError("Expected 156 model, seed, limit and training combinations")
    counts, targets = {}, {}
    for key, rows in data.items():
        if not isinstance(rows, list) or not 1 <= len(rows) <= 1250 or any(
            not isinstance(row, list) or len(row) != 4 or
            any(type(x) is not int or not 0 <= x <= 1250 for x in row) or not sum(row)
            for row in rows
        ):
            raise ValueError(f"Invalid component counts in {key}")
        array = np.array(rows, dtype=np.int64)
        limit = key.split("/")[2]
        labels = array.reshape(len(rows), 2, 2).sum(axis=2)
        if labels.sum() != 1250 or not np.array_equal(labels, targets.setdefault(limit, labels)):
            raise ValueError(f"Target totals differ for {key}")
        counts[key] = array
    return counts


def macro_f1(counts):
    tn, fp, fn, tp = counts.T
    errors = fp + fn
    return tn / np.maximum(2 * tn + errors, 1) + tp / np.maximum(2 * tp + errors, 1)


def calculate(counts):
    for k in LIMITS:
        n = len(counts[f"TF-IDF/42/k{k}/exact"])
        # One shared draw per replicate preserves pairing across all fits.
        rng = np.random.default_rng(2026)
        draws = rng.multinomial(n, np.full(n, 1.0 / n), size=2000)
        weights = np.vstack((np.ones(n, dtype=np.int64), draws))
        for model in MODELS:
            scores = {arm: np.stack([
                macro_f1(weights @ counts[f"{model}/{seed}/k{k}/{arm}"])
                for seed in seeds(model)]) for arm in ARMS}
            for arm in ALTERNATIVES:
                differences = 100 * (scores["exact"] - scores[arm])
                pooled = differences.mean(axis=0)
                lo, hi = np.quantile(pooled[1:], [0.025, 0.975])
                yield (model, k, arm), (pooled[0], lo, hi), differences[:, 0]


def replay(path):
    counts = load_counts(path)
    # The score table is used only for comparison after computing all estimates.
    estimates = list(calculate(counts))
    with (DATA / "donor_robustness_summary.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    table = {(r["model"], int(r["k"]), r["selection"]): r for r in rows}
    if len(rows) != 45 or set(table) != {item[0] for item in estimates}:
        raise ValueError("Table 2 must contain one row per comparison")
    positive = total = 0
    print("Model   k  Selection    Delta    Lower    Upper   (macro-F1 percentage points)")
    for key, values, individual in estimates:
        model, k, arm = key
        ref = table[key]
        if int(ref["training_seeds"]) != len(individual):
            raise ValueError(f"Seed count mismatch for {key}")
        for column, value in zip(COLUMNS, values):
            if not math.isclose(value, float(ref[column]), abs_tol=0.000500001, rel_tol=0):
                raise ValueError(f"{key} {column}: computed {value:.6f}, reported {ref[column]}")
        positive += int((individual > 0).sum())
        total += len(individual)
        print(f"{model:7} {k}  {arm:8}  " + " ".join(f"{x:8.3f}" for x in values))
    print(f"PASS  {len(counts)} fits, {positive}/{total} positive individual differences")
    print("PASS  Table 2 matches all 45 estimates and 90 nominal interval endpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", nargs="?", type=Path, default=DATA / "table2_counts.json.bz2")
    try:
        replay(parser.parse_args().counts)
    except (OSError, ValueError, KeyError, EOFError) as error:
        parser.error(str(error))
