"""Cross-check reported tabular results, without training or resampling."""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(relative):
    with (RESULTS / relative).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def check(value, expected, name, tolerance=1e-10):
    require(math.isclose(float(value), float(expected), rel_tol=0, abs_tol=tolerance),
            f"{name} mismatch, calculated {value}, expected {expected}")


def unique(rows, key):
    indexed = {key(row): row for row in rows}
    require(len(rows) == len(indexed), "Duplicate result key")
    return indexed


def reuse():
    splits = unique(read("solution_reuse/natural_partitions.csv"), lambda r: int(r["reuse"]))
    require(set(splits) == {1, 2, 3, 5}, "Wrong reuse levels")
    for k, delta in [(1, 1.86), (2, 5.93), (3, 10.30), (5, 20.00)]:
        row = splits[k]
        check(100*(float(row["pair_f1"])-float(row["component_f1"])), delta, f"split gap k={k}")
    curves = unique(read("solution_reuse/leakage_response.csv"),
                    lambda r: (int(r["k"]), r["model"], int(r["exposure"])))
    require(len(curves) == 80, "Unexpected curve size")
    for (k, model, e), row in curves.items():
        baseline = float(curves[k, model, 0]["macro_f1"])
        # Source scores and changes are rounded independently to four places.
        check(float(row["macro_f1"])-baseline, row["delta"], (k, model, e), 0.000151)
    check(100*float(curves[5, "TFIDF", 100]["delta"]), 7.76, "fixed targets versus no donors")
    donors = unique(read("solution_reuse/matched_donor.csv"),
                    lambda r: (r["model"], int(r["reuse"])))
    require(set(donors) == {(m,k) for m in ["TF-IDF","M1","XTrue","G-AST","G-Seq"]
                            for k in [2,3,5]}, "Unexpected donor table")
    for key, row in donors.items():
        require(0 < float(row["lo_pp"]) <= float(row["delta_pp"]) <= float(row["hi_pp"]),
                f"Unexpected donor interval {key}")
    for k, v in zip(["delta_pp", "lo_pp", "hi_pp"], [6.08, 4.63, 7.52]):
        check(donors["TF-IDF", 5][k], v, k)
    print("PASS  TF-IDF at k=5, pp   split 20.00   no donor 7.76   alternative donor 6.08")
    print("PASS  80 curve points and 15 reported donor intervals checked for consistency")


def expanded():
    rows = unique(read("solution_reuse/donor_robustness_summary.csv"),
                  lambda r: (r["model"], int(r["k"]), r["selection"]))
    models = ("TF-IDF", "M1", "XTrue", "G-AST", "G-Seq")
    require(set(rows) == {(m,k,a) for m in models for k in (2,3,5)
                          for a in ("nearest","draw17","draw97")}, "Incomplete expanded design")
    for key, row in rows.items():
        lo, delta, hi = (float(row[f]) for f in ("lo95_pp","delta_pp","hi95_pp"))
        require(0 < lo <= delta <= hi <= 100, f"Unexpected interval {key}")
        check(row["training_seeds"], 1 if key[0]=="TF-IDF" else 3, key)
    values = [float(r["delta_pp"]) for r in rows.values()]
    check(min(values), 2.055, "minimum reported estimate")
    check(max(values), 11.228, "maximum reported estimate")
    original = unique(read("solution_reuse/matched_donor.csv"), lambda r: (r["model"],int(r["reuse"])))
    graph = unique(read("solution_reuse/graph_seed42.csv"),lambda r: (r["model"],int(r["k"])))
    require(set(graph) == {(m,k) for m in ("G-AST","G-Seq") for k in (2,3,5)}, "Missing refit")
    shifts = []
    for key, row in graph.items():
        a,b = float(row["original_replay_pp"]),float(row["refit_pp"])
        check(a,original[key]["delta_pp"],key,0.005001)
        require(a>0 and b>0 and abs(b-float(original[key]["delta_pp"]))>0.005001, key)
        shifts.append(abs(b-a))
    check(max(shifts),2.00927,"maximum refit change",0.000011)
    print("PASS  45 expanded estimates and bounds, six graph refits, maximum shift 2.01 pp")


def confirmed():
    config = ROOT / "configs"
    frozen = json.loads((config / "protocol_confirmatory.template.json").read_text())
    development = (config / "protocol_v1.json").read_bytes()
    require(hashlib.sha256(development).hexdigest() == frozen["development_protocol_sha256"],
            "Development protocol hash mismatch")
    check(json.loads(development)["sampling_seed"], 42, "candidate sampling seed")
    seeds = list(unique(read("confirmatory/per_seed_metrics.csv"), lambda r: r["prediction_set"]).values())
    require(len(seeds) == 37 and sum(int(r["pairs"]) for r in seeds) == 253395,
            "Wrong number of prediction sets or rows")
    summary = unique(read("confirmatory/model_summary.csv"), lambda r:r["model"])
    require(len(summary) == 13, "Missing model summary")
    for model, row in summary.items():
        runs = [r for r in seeds if r["model"] == model]
        require(len(runs) == int(row["runs"]), model)
        if model != "TF-IDF":
            require(sorted(int(r["seed"]) for r in runs) == [42,123,456], f"Seeds for {model}")
        for metric in ("macro_f1", "accuracy", "roc_auc", "tie_neutral_accuracy"):
            values = [float(r[metric]) for r in runs]
            check(st.mean(values), row[metric+"_mean"], model+" "+metric)
            if len(runs)>1:
                check(st.stdev(values), row[metric+"_sd"], model+" "+metric+" SD")
    means = {m:float(r["macro_f1_mean"]) for m,r in summary.items()}
    estimates = {
        "M1 minus TF-IDF": means["M1"]-means["TF-IDF"],
        "M1 minus Random-M1": means["M1"]-means["Random-M1"],
        "Specification correspondence interaction":
            (means["XTrue_correct"]-means["XTrue_permuted"]) -
            (means["XPerm_correct"]-means["XPerm_permuted"]),
        "G-AST minus G-Rewire": means["G-AST"]-means["G-Rewire"],
        "G-AST minus G-Seq": means["G-AST"]-means["G-Seq"]
    }
    contrasts = unique(read("confirmatory/primary_contrasts.csv"),lambda r:r["contrast"])
    require(set(contrasts) == set(estimates) == set(frozen["primary_contrasts"]), "Missing contrast")
    for name, value in estimates.items():
        row = contrasts[name]
        check(value,row["macro_f1_difference"],name)
        excludes = float(row["ci99_lower"]) > 0 or float(row["ci99_upper"]) < 0
        require(excludes == (name=="M1 minus Random-M1"), name)
    scratch = json.loads((RESULTS/"solution_reuse/scratch_graph_summary.json").read_text())
    for lang in ("python","java"):
        best = max((r for r in scratch["groups"] if r["language"]==lang),key=lambda r:r["mean_f1"])
        require((best["dim"],best["lr"]) == (64,0.0003), f"Scratch-GAT {lang}")
    print("PASS  37 sets, 253,395 predictions by count, 13 summaries, five primary estimates")
    print("PASS  Corrected Scratch-GAT validation selections for Java and Python")


def followup():
    rows = unique(read("supplementary/submitter_style_aggregate.csv"),lambda r:(r["condition"],r["model"]))
    def delta(c):
        return 100*(float(rows[c,"M1"]["macro_f1"])-float(rows[c,"Random-M1"]["macro_f1"]))
    estimates = {
        ("submitter_purge","Pretrained minus random (purged)"):delta("purged"),
        ("submitter_purge","Pretrained minus random (matched)"):delta("matched"),
        ("normalized_all","normalized_pretrained_minus_random"):delta("normalized"),
        ("normalized_all","change_in_pretraining_advantage"):delta("normalized")-delta("purged")
    }
    for name, code in [("M1","pretrained"),("Random-M1","random"),("TF-IDF","tfidf")]:
        purged = float(rows["purged",name]["macro_f1"])
        estimates["submitter_purge",name+": purged minus matched"] = 100*(purged-float(rows["matched",name]["macro_f1"]))
        estimates["normalized_all",code+"_normalized_minus_unmasked"] = 100*(float(rows["normalized",name]["macro_f1"])-purged)
    contrasts = unique(read("supplementary/submitter_style_contrasts.csv"),
                       lambda r:(r["population"],r["contrast"]))
    for key,value in estimates.items():
        check(value, contrasts[key]["difference_pp"], key, 0.000002)
    print("PASS  10 follow-up point estimates from reported means")
    print("Scope: summary checks only. No prediction-level replay, collision reanalysis, or interval estimation.")


if __name__ == "__main__":
    reuse()
    expanded()
    confirmed()
    followup()
