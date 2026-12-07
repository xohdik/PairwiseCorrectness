# PairwiseCorrectness

Research implementation for **What Drives Pairwise Program Correctness Ranking? A Multilingual Empirical Study of Evaluation Leakage, Representations, Specifications, and Graph Structure.**

The study examines evaluation leakage, pretrained representations, specification correspondence and graph structure in multilingual program correctness ranking.

## Confirmatory evaluation

- Six programming languages: C, C++, Java, JavaScript, Python and Ruby.
- Four matched reuse regimes, each containing 39,050 program pairs.
- 7,905 held-out pairs across 400 connected components.
- 30 locked neural checkpoints used in the study.
- 37 prediction sets containing 253,395 frozen predictions.
- Five primary statistical contrasts with 10,000 shared component-bootstrap resamples.

## Repository structure

| Path | Contents |
| --- | --- |
| `src/` | Core research implementation |
| `experiments/` | Experimental and training scripts |
| `configs/` | Experimental configuration files |
| `dependencies/` | Bundled parser implementations and licenses |
| `environment/` | Pinned statistical and parser dependencies |
| `reproduction/` | Statistical replay implementation |
| `results/` | Aggregate numerical results and diagnostics |
| `verification/` | Statistical replay and parser verification records |

## Statistical reproduction

The statistical replay was verified using Python 3.9.25 in the original computing environment.

```bash
python -m pip install -r environment/requirements-statistics.txt
```

The replay script accepts the complete frozen research archive as input and writes results to a new output directory:

```bash
bash reproduction/reproduce_statistics.sh ARCHIVE_DIR OUTPUT_DIR
```

The input archive must contain the frozen predictions, evaluation labels, protocol, reference results and original analyzer in the expected directory structure. The archive itself is not included in this repository. Statistical replay recalculates metrics and uncertainty intervals from recorded predictions; it does not retrain models or regenerate predictions.

## Results and verification

Aggregate performance tables and statistical contrasts are available in [`results/`](results/). The verified statistical replay reproduced four performance tables, five primary contrasts and 50,000 bootstrap contrast values exactly. The verification records also document AST parser smoke tests across six languages and DFG extraction smoke tests across four languages.

## License and upstream resources

See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md) for software licensing and upstream resource information. Bundled third-party parser code retains its original license notices.
