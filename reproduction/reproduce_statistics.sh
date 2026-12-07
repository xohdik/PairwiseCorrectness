#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || $# -ne 2 ]]; then
    echo "Usage:"
    echo "  bash reproduce_statistics.sh RELEASE_DIR OUTPUT_DIR"
    [[ "${1:-}" == "--help" ]] && exit 0
    exit 2
fi

RELEASE="$(realpath "$1")"
RESULTS="$(realpath -m "$2")"

if [[ -e "$RESULTS" ]]; then
    echo "Output directory must not already exist."
    exit 1
fi

case "$RESULTS/" in
    "$RELEASE/"*)
        echo "Output must be outside the frozen input package."
        exit 1
        ;;
esac

export PROTOCOL="$RELEASE/audit/confirmatory_protocol_v1"
export PRED="$PROTOCOL/frozen_predictions"
export ORIGINAL="$PROTOCOL/confirmatory_results"
export RESULTS

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

(
    cd "$RELEASE"
    sha256sum -c --quiet MANIFEST.sha256
)

mkdir -p "$RESULTS"

python -u "$ORIGINAL/analyze_confirmatory.py"

python - <<'PY'
import os
import hashlib
from pathlib import Path
import numpy as np

O = Path(os.environ["ORIGINAL"])
R = Path(os.environ["RESULTS"])

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

for name in (
    "per_seed_metrics.csv",
    "per_language_metrics.csv",
    "model_summary.csv",
    "language_summary.csv",
    "primary_contrasts.csv",
    "prediction_lock.json",
    "evaluation_access.json",
    "summary.json"
):
    assert digest(O / name) == digest(R / name), name
    print("[PASS]", name)

np.testing.assert_array_equal(
    np.load(O / "component_bootstrap_weights.npy"),
    np.load(R / "component_bootstrap_weights.npy")
)

with np.load(O / "bootstrap_replicates.npz") as a, \
     np.load(R / "bootstrap_replicates.npz") as b:

    assert set(a.files) == set(b.files)

    for name in sorted(a.files):
        np.testing.assert_array_equal(a[name], b[name])
        print("[PASS]", name)

print("[PASS] Exact statistical reproduction")
PY
