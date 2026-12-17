#!/usr/bin/env python3
"""Run from a repository checkout or the original experiment directory with Python 3.9+ and NumPy. No training or network.
Reads development predictions. Writes one new ZIP of aggregate checks and the
validated contrasts table in the current directory. Leaves all input files alone.
Optional environment overrides: PAIRWISE_AUDIT_ROOT, DONOR_RESULTS,
ORIGINAL_GRAPH_ROOT and ORIGINAL_MATCHED_ROOT (the folder holding design/).
"""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from datetime import datetime
import sys
import zipfile

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ORIGINAL = (Path.cwd()/"SHA256SUMS").is_file() and (Path.cwd()/"matched_donor.csv").is_file()
KIT = Path.cwd() if ORIGINAL else Path(__file__).resolve().parent
BASE = KIT if ORIGINAL else KIT.parents[1]
REFERENCE = KIT / "matched_donor.csv" if ORIGINAL else BASE / "results/solution_reuse/matched_donor.csv"
ROOT = Path(os.environ.get("PAIRWISE_AUDIT_ROOT", KIT.parent if ORIGINAL else Path.cwd()/"audit")).resolve()
OUT = Path(os.environ.get("DONOR_RESULTS", KIT / "results_v1")).resolve()
EXACT = ROOT / "controlled_leakage_pilot_20261205_200453"
OLD = Path(os.environ.get("ORIGINAL_GRAPH_ROOT", ROOT / "graph_leakage_pilot_20261205_205553"))
MODELS = ("TF-IDF", "M1", "XTrue", "G-AST", "G-Seq")
KS = (2, 3, 5)
ARMS = ("exact", "nearest", "draw17", "draw97")
KEYS = ("pair_id", "problem_id", "component_id", "language", "label")
SEEDS = (42, 123, 456)
TOL = 0.005001
LOG = []
WARNINGS = []
OLD_ROWS = []
# Only these exact ordered digest pairs have been verified as a path configuration edit.
PATH_EDITS = {
    "architecture_script_sha256": (
        "77f1a23b3f3eb9d10969b05b3c645f0e23d4334e0ba8b2a309316c8fc6dfbdaf",
        "bfbede47923765f3b1c2a2f9b6df03a670b890bf54823db6e6cc944f9d467701"),
    "training_script_sha256": (
        "1645dbd309354f4225191d0534d9fd9163058a1d3ccd8c44031869608642d937",
        "0adf693eed750e040e38f43761adb61562e2c4ca54ad480aebe4bdd4439f97f5"),
}

def say(line):
    print(line, flush=True)
    LOG.append(line)

def review(line):
    WARNINGS.append(line)
    say("REVIEW  " + line)

def check(ok, why):
    if not ok:
        raise ValueError(why)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for part in iter(lambda: fp.read(1048576), b""):
            h.update(part)
    return h.hexdigest()

def load(p):
    return json.loads(p.read_text(encoding="utf-8"))

def near(a, b, why):
    check(abs(float(a) - float(b)) < 1e-8, why)

def predict(path, model, k, seed, expected, manifest_hash=None, current=True):
    q = load(path / "summary.json")
    must = dict(model=model, reuse_limit=k, training_seed=seed, training_pairs=24895,
                evaluation_pairs=1250, test_evaluated=False, evaluation_used_for_selection=False)
    if model != "TF-IDF":
        must.update(fixed_epochs=10, exposure_percentage=100)
    if manifest_hash:
        must["arm_manifest_sha256"] = manifest_hash
    for key, value in must.items():
        check(q[key] == value, "metadata mismatch " + key)
    if model.startswith("G-"):
        check(q["aggregation"] == ("ast" if model == "G-AST" else "sequential"), "graph mode")
    files = q["file_hashes"]
    check("predictions.jsonl" in files, "missing prediction hash")
    for name, digest in files.items():
        check(Path(name).name == name, "unexpected filename")
        if current or name == "predictions.jsonl":
            check(sha(path / name) == digest, name + " hash mismatch")
    with (path / "predictions.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    ids = [tuple(r[key] for key in KEYS) for r in rows]
    check(len(ids) == 1250 and len({r[0] for r in ids}) == 1250, "target count or duplicates")
    if expected is not None:
        check(ids == expected, "target identities, labels or order differ")
    p = np.array([r["probability_right_accepted"] for r in rows], dtype=float)
    check(np.all((0 <= p) & (p <= 1)), "invalid probability")
    return ids, p, q

def measure(y, p, inverse=None, weights=None):
    # Confusion cells TN, FP, FN, TP for strict p > 0.5.
    cell = 2*y + (p > .5).astype(int)
    if weights is None:
        a, b, c, d = np.bincount(cell, minlength=4).astype(float)
    else:
        counts = np.bincount(4*inverse + cell, minlength=4*weights.shape[1]).reshape(-1, 4)
        a, b, c, d = (weights @ counts).T
    return a / np.maximum(1, 2*a+b+c) + d / np.maximum(1, 2*d+b+c)

def previous_roots():
    explicit = os.environ.get("ORIGINAL_MATCHED_ROOT")
    if explicit:
        return [Path(explicit)]
    roots = set()
    for pattern in ("*/design/k2/arm_manifest.json", "*/*/design/k2/arm_manifest.json"):
        for f in ROOT.glob(pattern):
            root = f.parents[2]
            if (root / "G-AST").is_dir() or (root / "G-Seq").is_dir():
                roots.add(root)
    return sorted(roots)

def compare_old(m, k, targets, y, saved, ref, roots):
    tag = f"{m} k={k}"
    old_scores = {}
    result = {"model":m, "k":k, "reference_pp":ref}
    for arm in ARMS[:2]:
        pp, meta, f1, _ = saved[42, arm]
        result["new_" + arm + "_f1"] = f1
        try:
            if arm == "exact":
                root = OLD
                manifest = EXACT / f"k{k}_exposure100" / "arm_manifest.json"
            else:
                candidates = [r for r in roots if (r/m/f"k{k}_exposure100"/"summary.json").exists()]
                if len(candidates) > 1:
                    candidates = [r for r in candidates if (r/"comparison.json").exists() and
                                  load(r/"comparison.json").get("purpose") == "matched_donor_counterfactual_exposure"]
                check(len(candidates)==1, f"{len(candidates)} original matches, set ORIGINAL_MATCHED_ROOT")
                root = candidates[0]
                manifest = root / "design" / f"k{k}" / "arm_manifest.json"
            sub = root / m / f"k{k}_exposure100"
            if not (sub / "summary.json").exists():
                raise ValueError("original summary unavailable")
            _, p0, q0 = predict(sub, m, k, 42, targets, current=False)
            old_scores[arm] = measure(y, p0)
            near(old_scores[arm], q0["metrics"]["macro_f1"], "old score mismatch")
            fields = ("batch_size","learning_rate","weight_decay","trainable_parameters","graph_cache_sha256",
                      "dataset_summary_sha256","arm_manifest_sha256","observed_exposure",
                      "architecture_script_sha256","training_script_sha256")
            changed = [f for f in fields if f not in q0 or f not in meta or q0[f] != meta[f]]
            if not manifest.is_file() or sha(manifest) != q0["arm_manifest_sha256"]:
                changed.append("original_manifest_file")
            result["old_" + arm + "_f1"] = old_scores[arm]
            result[arm + "_metadata_differences"] = ",".join(changed) or "none"
            result[arm + "_changed_decisions"] = int(np.sum((pp>.5) != (p0>.5)))
            result[arm + "_mean_abs_prob_change"] = float(np.mean(abs(pp-p0)))
            result[arm + "_changed_probabilities"] = int(np.sum(pp != p0))
            path_edits = [key for key in changed if key in PATH_EDITS and
                          (q0.get(key), meta.get(key)) == PATH_EDITS[key]]
            if path_edits:
                say(f"{tag} {arm} verified path configuration changes in " + ", ".join(path_edits))
            remaining = [key for key in changed if key not in path_edits]
            if remaining:
                review(f"{tag} {arm} check " + ", ".join(remaining))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            old_scores.pop(arm, None)
            reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            review(f"{tag} {arm} original comparison incomplete ({reason})")
    new = 100*(saved[42,"exact"][2]-saved[42,"nearest"][2])
    result.update(new_seed42_pp=new, drift_pp=new-ref)
    old_str = "unavailable"
    if len(old_scores) == 2:
        old = 100*(old_scores["exact"] - old_scores["nearest"])
        result.update(old_seed42_pp=old, new_minus_old_pp=new-old)
        old_str = f"{old:+.5f}"
        if abs(old-ref)>TOL:
            review(tag + " original predictions disagree with rounded reference")
    say(f"{tag} nearest | table {ref:+.2f} | original {old_str} | rerun seed 42 {new:+.5f} | rerun minus table {new-ref:+.5f} pp")
    OLD_ROWS.append(result)

def main():
    check(REFERENCE.is_file(), "Missing historical reference CSV")
    cfg = load(OUT / "design.json")
    check(cfg["kit"] == sha(KIT/"SHA256SUMS"), "run from the matching original or repository kit")
    for line in (KIT/"SHA256SUMS").read_text().splitlines():
        digest, fn = line.split("  ", 1)
        check(sha(BASE/fn)==digest, "kit file changed " + fn)
    check(cfg["neural_seeds"]==list(SEEDS) and cfg["samples"]==2000 and cfg["bootstrap_seed"]==2026
          and cfg["test_evaluated"] is False and cfg["arms"]==list(ARMS) and cfg["limits"]==list(KS)
          and cfg["epochs"]==10 and cfg["draw_seeds"]==[17,97], "design mismatch")
    for name, digest in cfg["inputs"].items():
        check(sha(ROOT/name)==digest, "study input summary changed")
    with REFERENCE.open() as f:
        refs = {(r["model"], int(r["reuse"])):float(r["delta_pp"]) for r in csv.DictReader(f)}
    csvdata = (OUT/"contrasts.csv").read_bytes()
    rows = list(csv.DictReader(io.StringIO(csvdata.decode("utf-8-sig"))))
    table = {(r["model"],int(r["k"]),r["donors"],r["seed"]):r for r in rows}
    check(len(table)==len(rows)==153, "expected 153 distinct rows")
    say("Development donor replay. Units are macro-F1 percentage points.")
    say("Checking saved predictions and aggregate results. No new model fits.")
    roots = previous_roots()
    say(f"Original matched donor folders found or specified: {len(roots)}")
    for model in MODELS[-2:]:
        env = envs[model]
        say(model + " " + " ".join(f"{key}={env.get(key,'?')}" for key in ("python","numpy","torch","pyg","gpu")))
    fits = flags = positive = above = 0
    individual = {m:[] for m in MODELS}
    for k in KS:
        am = EXACT/f"k{k}_exposure100"/"arm_manifest.json"
        hashes = {"exact":sha(am)}
        check(hashes["exact"]==load(am.parent/"summary.json")["arm_manifest_sha256"], "exact manifest changed")
        target_ids = load(am)["evaluation_pair_ids"]
        md = OUT/"manifests"/f"k{k}"
        audit = load(md/"audit.json")
        for arm in ARMS[1:]:
            path = md/arm/"arm_manifest.json"
            hashes[arm] = sha(path)
            check(hashes[arm]==audit[arm]["sha256"] and load(path)["evaluation_pair_ids"]==target_ids, "alternative manifest mismatch")
            check(audit[arm]["exposure"]["any_code_seen"]==0, "unexpected recorded overlap")
        say(f"k={k} changed donors vs nearest, draw17 / draw97: {audit['nearest_vs_draw17']} / {audit['nearest_vs_draw97']}")
        targets = None
        for m in MODELS:
            seeds = (42,) if m=="TF-IDF" else SEEDS
            saved = {}
            for s in seeds:
                for arm in ARMS:
                    path = OUT/"runs"/m/str(s)/f"k{k}"/arm
                    ids,p,q = predict(path,m,k,s,targets,hashes[arm])
                    if targets is None:
                        targets = ids
                        check([a[0] for a in ids]==target_ids, "target ordering mismatch")
                        y = np.array([a[-1] for a in ids],dtype=int)
                        check(set(y)=={0,1}, "nonbinary targets")
                        comp, inv = np.unique([a[2] for a in ids], return_inverse=True)
                        n = len(comp)
                        w = np.random.default_rng(2026).multinomial(n,np.full(n,1./n),size=2000).astype(float)
                    score = measure(y,p)
                    if m != "TF-IDF":
                        near(score,q["metrics"]["macro_f1"],"stored F1 mismatch")
                    if m.startswith("G-"):
                        check(q["graph_cache_sha256"]==envs[m]["cache_sha256"],"graph cache mismatch")
                    saved[s,arm] = (p,q,score,measure(y,p,inv,w))
                    fits += 1
            for arm in ARMS[1:]:
                for label in [str(s) for s in seeds] + (["mean"] if len(seeds)>1 else []):
                    selected = seeds if label=="mean" else (int(label),)
                    row = table[m,k,arm,label]
                    a,b = [np.mean([saved[s,t][2] for s in selected]) for t in ("exact",arm)]
                    dist = np.mean([saved[s,"exact"][3]-saved[s,arm][3] for s in selected],axis=0)
                    lo,hi = np.quantile(dist*100,[.025,.975])
                    delta = 100*(a-b)
                    for key, val in dict(exact_f1=a,alternative_f1=b,delta_pp=delta,lo95_pp=lo,hi95_pp=hi,components=n).items():
                        near(row[key],val,f"{m} k={k} {arm} {label} {key} mismatch")
                    if label=="42" and arm=="nearest":
                        ref = refs[m,k]
                        near(row["reference_pp"],ref,"reference mismatch")
                        near(row["drift_pp"],delta-ref,"drift mismatch")
                        if abs(delta-ref)>TOL:
                            flags += 1
                            say(f"FLAG {m} k={k} seed 42 minus rounded table {delta-ref:+.5f} pp")
                    if label!="mean":
                        individual[m].append(delta)
                    if label=="mean" or m=="TF-IDF":
                        positive += int(delta>0)
                        above += int(lo>0)
            if m.startswith("G-"):
                compare_old(m,k,targets,y,saved,refs[m,k],roots)
    check(fits==156,"fit count")
    for m,v in individual.items():
        say(f"{m} positive individual contrasts {sum(x>0 for x in v)}/{len(v)} | range {min(v):+.5f} to {max(v):+.5f}")
    say(f"Replayed {fits} fits, 153 rows including intervals | positive {positive}/45 | nominal lower limits above zero {above}/45")
    say(f"Rerun seed-42 flags {flags}/15 | original comparison warnings {len(WARNINGS)}")
    say("The replay checks arithmetic and file consistency. It cannot diagnose the cause of variation across training runs.")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(key for r in OLD_ROWS for key in r)))
    writer.writeheader()
    writer.writerows(OLD_ROWS)
    name = "donor_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".zip"
    with zipfile.ZipFile(name,"x",zipfile.ZIP_DEFLATED) as z:
        z.writestr("contrasts.csv",csvdata)
        z.writestr("graph_seed42.csv",buf.getvalue())
        z.writestr("audit.txt","\n".join(LOG)+"\n")
    print("Aggregate report saved:",name)

if __name__=="__main__":
    try:
        envs = {m:load(OUT/"environment"/(m+".json")) for m in MODELS[-2:]}
        main()
    except (ValueError, KeyError, OSError, TypeError, IndexError) as err:
        sys.exit("Audit stopped. No training required. " + str(err))
