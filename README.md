# Solution Reuse and Evaluation Leakage in Pairwise Code Ranking Across Six Programming Languages

Can a ranker identify which of two submissions an online judge accepted? Even when every pair is unique, a program in the test set may already appear in training. This repository provides a split audit for benchmark builders and the data and code to reproduce the matched solution comparisons in Table 2.

## Quick start

Use Python 3.9 or later. The first two checks use only the Python standard library. The Table 2 replay runs on a CPU with NumPy. Run these commands from a terminal.

~~~bash
git clone https://github.com/xohdik/PairwiseCorrectness.git
cd PairwiseCorrectness
python benchmark.py
python benchmark.py audit examples/pairs.csv
python -m pip install numpy
python benchmark.py replay
~~~

| Command | Expected result |
|---|---|
| `python benchmark.py` | Verifies file checksums, checks reported scores and recomputes the five primary point estimates from per-seed metrics. |
| `python benchmark.py audit examples/pairs.csv` | In the four example test pairs, two programs appear in training or validation. No complete test pair appears in either split. |
| `python benchmark.py replay` | Recomputes 45 macro-F1 differences and 90 nominal interval endpoints from 156 fits and compares them with Table 2. |

## Audit your benchmark

Replace [examples/pairs.csv](examples/pairs.csv) with your own file. Use one row per pair and stable program hashes across splits. The audit checks both positions and reports only counts.

~~~bash
python benchmark.py audit pairs.csv > overlap.json
~~~

The [benchmark guide](examples/README.md) describes the five columns, how to interpret the output and how to enforce a split with no program overlap.

## Interpret the results

We study C, C++, Java, JavaScript, Python and Ruby. At a reuse limit of five, three TF-IDF comparisons illustrate how the choice of baseline changes the result.

| Comparison | Macro-F1 gain in percentage points | What changes |
|---|---:|---|
| Random split versus component split | 20.00 | Which pairs enter training and evaluation |
| Exact solution versus no donor | 7.76 | Exposure to the problem and its accepted solution |
| Exact solution versus nearest alternative | 6.08 | Which accepted solution for the same problem appears in training |

The last two comparisons hold 1,250 targets fixed. [Table 2](results/solution_reuse/donor_robustness_summary.csv) compares five models, three reuse limits and three ways to choose an alternative. The [methods guide](results/solution_reuse/README.md) explains donor selection, statistical uncertainty and the variation between repeated graph fits.

The five [primary test comparisons](results/confirmatory/primary_contrasts.csv) use a separate set of 7,905 pairs across 400 components. The [submitter and style analyses](results/supplementary/README.md) are retrospective.

## Data and code

- [Reproduction guide](reproduction/README.md) lists the inputs for each analysis, including the [training commands](reproduction/donors/README.md) and statistical archives.
- [Study design](configs/README.md) links the sampling rules, validation settings and test protocol.
- [Project CodeNet](https://github.com/IBM/Project_CodeNet) and [HumanEvalPack](https://huggingface.co/datasets/bigcode/humanevalpack) provide the source programs. See [third-party resources](THIRD_PARTY.md) for model sources and licenses.
- [Code license](LICENSE) applies to the authors’ software. Third-party parsers retain their own notices.
