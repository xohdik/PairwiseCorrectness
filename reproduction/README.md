# Reproduce the reported results

Run commands from the repository root. The first two procedures work offline once Python and NumPy are installed. Neither requires a GPU.

## Check the tables

~~~bash
python benchmark.py
~~~

The [checker](check_reported_scores.py) verifies the reported curves and comparisons, calculates five primary test estimates from per-seed scores and checks ten follow-up differences against aggregate means. This step uses the numbers in [results](../results/).

## Recompute Table 2

~~~bash
python -m pip install numpy
python benchmark.py replay
~~~

The [input file](../results/solution_reuse/table2_counts.json.bz2) is bzip2-compressed JSON. Each key identifies a model, training seed, reuse limit and training condition. Each of 311 rows per fit holds true negatives, false positives, false negatives and true positives for a connected component. A prediction is positive if the probability of accepting the right program exceeds 0.5. Rows follow the same component order across conditions at a given limit. Counts sum to 1,250 pairs per fit. The file contains no program text, submitter identifiers or model parameters.

The [replay script](table2.py) checks component label totals, computes macro-F1 and subtracts the alternative score from the exact score. It uses the same 2,000 component resamples for paired fits at each limit, with NumPy seed 2026. For neural models it averages differences over seeds within each resample. The 2.5th and 97.5th percentiles give the nominal interval. The script reads the reported CSV only after computing the estimates. All 45 rows must agree within rounding to three decimals.

This reproduces the statistics conditional on the fitted models and selected donors. To generate predictions, follow the [training and prediction guide](donors/README.md). The study server holds the training caches, fitted checkpoints and per-pair donor outputs. Pretrained base models are listed in [third-party resources](../THIRD_PARTY.md).

## Replay separate statistical archives

These Linux commands apply when you have the named archives. Use a Python 3.9 environment with [pinned dependencies](../environment/requirements-statistics.txt) and new output directories outside the inputs. Leave Python assertions enabled.

~~~bash
python -m pip install -r environment/requirements-statistics.txt
bash reproduction/reproduce_statistics.sh /path/to/extracted-release /path/to/new-primary-results
bash reproduction/replay_revision_archive.sh /path/to/PairwiseCorrectness_Supplementary_Artifacts.tar.gz /path/to/new-additional-results
~~~

| Archive | Contents and use |
|---|---|
| `PairwiseCorrectness_Statistical_Artifacts.tar.gz` | Extract first. Pass the directory containing `MANIFEST.sha256` and `audit/confirmatory_protocol_v1` to the first launcher. It uses 37 frozen prediction sets and verifies the five primary test contrasts and their bootstrap replicates. |
| `PairwiseCorrectness_Supplementary_Artifacts.tar.gz` | Pass the compressed file directly to the second launcher. It verifies the archive hash and runs the additional statistical checks. |
| `PairwiseCorrectness_Followup_Artifacts.tar.gz` | Numerical inputs and reference results for submitter, style and instruction-model analyses. The two launchers above cover the first two archives only. See the [summary tables](../results/supplementary/README.md) and [instruction protocol](../experiments/llm_protocol/README.md). |

The archive inventory describes the December 8, 2026 deposit. The Table 2 component counts are distributed directly in this repository.

## Test the implementation

Use an environment with NumPy and Pygments for the following checks.

~~~bash
python -m unittest discover -s tests -v
python evaluation/audit_normalized_overlap.py --self-test
python evaluation/audit_near_duplicates.py --self-test
for script in splits/*.py
do
    python "$script" --self-test || exit 1
done
~~~
