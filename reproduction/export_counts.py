"""Export aligned component confusion counts from saved donor predictions."""
import argparse
import bz2
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from table2 import MODELS, LIMITS, ARMS, seeds


def export(runs, destination):
    result = {}
    for k in LIMITS:
        reference = None
        for model in MODELS:
            for seed in seeds(model):
                for arm in ARMS:
                    key = f"{model}/{seed}/k{k}/{arm}"
                    folder = runs / key
                    meta = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                    data = (folder / "predictions.jsonl").read_bytes()
                    if hashlib.sha256(data).hexdigest() != meta["file_hashes"]["predictions.jsonl"]:
                        raise ValueError(f"Prediction checksum mismatch in {key}")
                    counts = defaultdict(lambda: [0] * 4)
                    targets = []
                    for line in data.splitlines():
                        row = json.loads(line)
                        comp, label = row["component_id"], row["label"]
                        prob = row["probability_right_accepted"]
                        if label not in (0, 1) or not math.isfinite(prob) or not 0 <= prob <= 1:
                            raise ValueError(f"Invalid label or score in {key}")
                        targets.append((row["pair_id"], comp, label))
                        counts[comp][2 * int(label) + int(prob > 0.5)] += 1
                    if reference is None:
                        reference = targets
                    if len({r[0] for r in targets}) != 1250 or len(targets) != 1250 or targets != reference:
                        raise ValueError(f"Target count or order mismatch in {key}")
                    result[key] = [counts[c] for c in sorted(counts)]
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    with destination.open("xb") as stream:
        stream.write(bz2.compress(payload))
    print(f"Wrote {len(result)} sets of component counts to {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        export(args.runs, args.destination)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
