# Matched solution reuse

The [summary checker](../check_reported_scores.py) works without the original data. The commands below are for a Linux machine with the study inputs. They rebuild training conditions or replay saved predictions. They never use reserved test pairs for fitting or selecting checkpoints.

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

The repository version points to the existing experiment modules and uses a separate file inventory. It keeps a distinct protocol lock to prevent mixing outputs with the original server kit. Use an empty output folder for this runner. The [original matched comparison](../../experiments/matched_donor_pilot.py) uses a previously fitted exact arm. This runner fits both conditions. Its nearest-match seed-42 check uses a tolerance of 0.005001 percentage points against the old two-decimal table. An asterisk marks a difference in that single seed even when the printed row is a three-seed mean.

## Replay on a machine with saved predictions

~~~bash
python reproduction/donors/audit_donor_runs.py
~~~

The audit requires the full results folder with the matching checksum inventory, recorded input summaries, arm manifests, predictions and fit files. It recomputes macro-F1 and paired bootstrap intervals without retraining. For outputs created by the earlier server kit, run the audit from inside that kit with its original files intact. To compare the original graph fits, set ORIGINAL_GRAPH_ROOT to the original exposure experiment folder and ORIGINAL_MATCHED_ROOT to the folder containing the original design and nearest-match model outputs. The audit reports the two verified path configuration changes separately and retains their metadata differences in the CSV. Other script mismatches remain warnings. Missing historical files trigger warnings and leave the new replay separate. Each completed audit writes a timestamped ZIP containing only aggregate comparisons and a check log in the working directory.

See the [results guide](../../results/solution_reuse/README.md) for the selection rules, inference limits and observed refit differences.
