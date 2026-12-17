# Matched solution reuse

To reproduce Table 2 from the included counts, run `python benchmark.py replay` in the repository root with NumPy installed. The commands below are for a Linux machine with the study inputs. They rebuild training conditions or replay saved predictions. They never use reserved test pairs for fitting or selecting checkpoints.

## Inputs

Use a Python 3.9+ environment with NumPy and scikit-learn. Neural fits also require a compatible CUDA installation and PyTorch. Graph models require PyTorch Geometric. The graph refits used Python 3.9.25, NumPy 1.26.4, PyTorch 2.1.2+cu121, PyTorch Geometric 2.6.1 and a Tesla P40. Keep Python assertions enabled.

Set PAIRWISE_AUDIT_ROOT to a directory containing the following study outputs.

- primary_cohort_v1_20261204_154801 with the summary and pair lists for k = 1, 2, 3 and 5
- controlled_leakage_pilot_20261205_200453 with k2_exposure100, k3_exposure100 and k5_exposure100
- embedding_cache_fold0_v1_20261204_161409 with source manifests for TF-IDF and feature shards for M1 and XTrue
- structural_cache_fold0_20261205_191304 with the graph cache for G-AST and G-Seq

For lexical fits, CODENET_ROOT should contain the CodeNet data folder. To check lexical exclusions independently, recount.py reads the saved lexical issues and exclusion records. It accepts explicit --issues and --groups paths. It checks the recorded exclusions without repeating tokenization.

## Fresh fits

Run from the repository root. Replace the example paths with local paths. Keep outputs outside the repository. An input check reports missing files without initiating a fit.

~~~bash
export PAIRWISE_AUDIT_ROOT=/path/to/study-inputs
export CODENET_ROOT=/path/to/Project_CodeNet
export DONOR_RESULTS=/path/to/new-output
python reproduction/donors/run.py check
python reproduction/donors/run.py plan
python reproduction/donors/run.py cpu
CUDA_VISIBLE_DEVICES=0 python reproduction/donors/run.py gpu
python reproduction/donors/run.py report
~~~

The plan checks membership, labels, exposure and target alignment. To fit only one neural condition, add --model G-AST --k 5 to the gpu command. It runs 12 fits for this model and limit. The full runner reuses completed files after integrity checks. Run one command at a time per output folder. Never commit raw manifests, identifiers, prediction files or checkpoints.

Use a separate output directory for each protocol lock. The [nearest-match study](../../experiments/matched_donor_pilot.py) reuses a fitted exact condition. The Table 2 runner fits all four conditions. An asterisk compares the seed-42 nearest contrast with the two-decimal reference, using a tolerance of 0.005001 percentage points. It applies only to that seed, even beside a mean.

## Replay from saved predictions

~~~bash
python reproduction/donors/audit_donor_runs.py
~~~

Use the runner and checksum inventory associated with the outputs. Keep the input summaries, donor manifests, predictions and fit files together. The audit recomputes macro-F1 and paired bootstrap intervals without retraining. For the graph comparison, point `ORIGINAL_GRAPH_ROOT` to the exact exposure experiment and `ORIGINAL_MATCHED_ROOT` to the design and nearest-match outputs. The audit distinguishes the verified path changes from other script differences. It writes a timestamped ZIP of aggregate comparisons and a check log.

For an independent check of the component counts, run the following from the repository root with the completed output directory. The export verifies prediction checksums and target order before writing a new file.

~~~bash
python reproduction/export_counts.py "$DONOR_RESULTS/runs" counts.json.bz2
python benchmark.py replay counts.json.bz2
~~~

See the [results guide](../../results/solution_reuse/README.md) for selection rules and variation between fits.
