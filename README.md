# PairwiseCorrectness

Research code for **Solution Reuse and Evaluation Leakage in Pairwise Code Ranking Across Six Programming Languages**.

We study whether a ranker can identify the submission an online judge accepted when two programs address the same problem in the same language. Each pair contains one accepted submission and one marked Wrong Answer. Pair construction can expose an accepted program to a model before it encounters that program in a new evaluation pair.

## Check reported results

Run the table checks from the repository root with Python 3.9 or later. They use the standard library. The second command verifies the file inventory on Linux.

~~~bash
python reproduction/check_reported_scores.py
sha256sum -c MANIFEST.sha256
~~~

The checker recomputes the five primary point estimates from per-seed scores and checks ten follow-up estimates against aggregate means. It also checks the 45 matched comparisons and six graph refit differences. The TF-IDF examples below illustrate why the choice of comparison matters. Estimating intervals from individual predictions requires additional inputs.

| Comparison at reuse limit 5 | Macro-F1 difference in percentage points | What changes |
|---|---:|---|
| Random versus component split | +20.00 | Training and evaluation membership |
| Exact donor versus no donor | +7.76 | Exposure to the problem and its solution on 1,250 fixed targets |
| Exact versus alternative donor | +6.08 | Which accepted solution appears in training for the same problem |

See the [solution reuse tables](results/solution_reuse/README.md) for the sampling procedure, donor selection and uncertainty. The three estimates have different baselines. The matched estimate pools all six languages.

## Matched solution reuse

The [expanded experiment](results/solution_reuse/donor_robustness_summary.csv) compares the exact solution with three sets of alternatives on 1,250 fixed evaluation pairs per reuse limit. We keep the problem, language, wrong answer, order and labels fixed. The five models, three limits and three selections give 45 estimates. The gains range from 2.055 to 11.228 macro-F1 percentage points. The four neural models use three training seeds each.

The [original estimates](results/solution_reuse/matched_donor.csv) and the [seed-42 graph comparisons](results/solution_reuse/graph_seed42.csv) remain separate. Replaying the original graph predictions recovered the six rounded values. Refitting gave different estimates, all in the same direction. See the [methods and limitations](results/solution_reuse/README.md) and the [runner instructions](reproduction/donors/README.md).

## Study design and held-out evaluation

Each of four reuse limits produces 39,050 pairs across 2,277 CodeNet problems in C, C++, Java, JavaScript, Python and Ruby. The constructions share submissions. We use 31,145 training and validation pairs per limit for split and donor experiments. Only the evaluation with a reuse limit of one on fold 0 supplies the five prespecified contrasts.

- 7,905 test pairs across 400 connected components.
- 30 neural checkpoints and 37 prediction sets containing 253,395 predictions. Re-evaluating two models with shuffled descriptions across three seeds adds six sets, and TF-IDF adds one.
- Five primary comparisons with 10,000 shared component-bootstrap draws. Only the pretrained versus random encoder interval excludes zero after adjustment.

## Code and configuration guide

| Path | Purpose |
| --- | --- |
| [datasets](datasets/) and [evaluation](evaluation/) | Submission selection, tokenization and overlap checks |
| [splits](splits/) | Component construction, screening and fold allocation |
| [experiments](experiments/) | Experiments and fitting, including the [matched comparison](experiments/matched_donor_pilot.py) |
| [configs](configs/) | Sampling protocol and original confirmatory template |
| [reproduction](reproduction/) | Summary checks and statistical replay utilities |
| [results](results/) and [verification](verification/) | Tables and original study-server verification records |
| [environment](environment/) and [dependencies](dependencies/) | Statistical and parser environments, parser sources and licenses |
| [scripts](scripts/) and [src](src/) | Historical experiments and model code. The earlier experiment suite uses a different workflow. |

The [sampling protocol](configs/protocol_v1.json) records sampling seed 42. Read the [confirmatory template](configs/protocol_confirmatory.template.json) as a historical record. The template preserves the initial Scratch-GAT settings. After correction of the graph batching order, the [second sweep](experiments/scratch_graph_sweep_v2.py) selected 64 dimensions and learning rate 0.0003 for both Java and Python. See the [validation summary](results/solution_reuse/scratch_graph_summary.json). The template alone does not specify the final checkpoints.

Training scripts rely on CodeNet and intermediate study files. In particular, the matched-donor experiment reads cached runs via PAIRWISE_AUDIT_ROOT and CODENET_ROOT. For checks without those inputs, use the reported-score command above. For dataset construction tests, run the following commands from the repository root. The lexical checks require Pygments.

~~~bash
python -m unittest discover -s tests -v
python evaluation/audit_normalized_overlap.py --self-test
python evaluation/audit_near_duplicates.py --self-test
for script in splits/*.py
do
    python "$script" --self-test || exit 1
done
~~~

## Scope of reproduction

This checkout includes source, configuration, aggregate tables and verification records. It excludes the source datasets, split manifests, cached representations, model weights, individual predictions and bootstrap arrays. The commands above check the included numbers. Recomputing statistical intervals requires the underlying records.

For users with the original local research files, [the confirmatory launcher](reproduction/reproduce_statistics.sh) takes an extracted statistical release and a new output path. The [additional analyses launcher](reproduction/replay_revision_archive.sh) takes the separate revision archive and a new output path. Use the corresponding pinned dependencies and an output path outside the input folder. On the study server, replay verified 50,000 bootstrap contrast values and 281 additional checks. These checks do not establish independent reproduction on another machine.

The [submitter and style analyses](results/supplementary/README.md#retrospective-submitter-and-style-interventions) and [instruction-model diagnostics](experiments/llm_protocol/README.md) are follow-ups. Their individual observations and a standalone follow-up replay program are outside this checkout. HumanEvalFix was examined while designing the study, so its results are exploratory.

## License and upstream resources

See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md) for software licensing and upstream resource information. Bundled third-party parser code retains its applicable license notices.
