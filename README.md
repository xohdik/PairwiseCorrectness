# PairwiseCorrectness

Research implementation for **Evaluation Leakage and Predictive Signals in Pairwise Program Correctness Ranking: A Multilingual Empirical Study.**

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

The versioned [statistical reproduction archive (Zenodo v1)](https://doi.org/10.5281/zenodo.24948829) contains 156,200 pair-list records across four reuse regimes, partition assignments, held-out labels, 253,395 frozen predictions, reference results, bootstrap arrays and the statistical replay implementation.

Download and extract the archive from Zenodo. From the extracted directory, run the following commands using Python 3.9.25:

```bash
python -m pip install -r requirements.txt
sha256sum -c MANIFEST.sha256
bash reproduce.sh /path/to/new/output
```

The output directory must not already exist and must be outside the extracted archive. Statistical replay recalculates metrics and uncertainty intervals from recorded predictions. It does not retrain models or regenerate predictions.

DOI: [10.5281/zenodo.24948829](https://doi.org/10.5281/zenodo.24948829).

## Revision v2 supplementary reproduction

The [published v2 archive](https://doi.org/10.5281/zenodo.24964482) retains the complete original statistical archive and adds `PairwiseCorrectness_Revision_Supplement.tar.gz`.

The supplementary evidence covers component concentration, submitter overlap, lexical shortcut controls, five independent random encoder initializations, nine primary-model external-transfer runs and twelve synthetic instrument-sensitivity runs. Statistical replay verified 281 numerical checks in the original computing environment, including after extraction. The original confirmatory contrasts remain unchanged.

Download and extract the supplementary archive from Zenodo v2. In the extracted `revision_supplement` directory, using the Python version in `environment.json`, run:

```bash
python -m pip install -r requirements.txt
sha256sum -c MANIFEST.sha256
python reproduce_revision.py /path/to/new/output
```

Alternatively, after installing the archive's pinned dependencies, run the repository's [archive replay launcher](reproduction/replay_revision_archive.sh) with the downloaded archive and a new output directory. The launcher checks the archive SHA-256 and internal manifest before invoking the published replay.

Selected supplementary findings and reproduction scope: [results/revision_v2/](results/revision_v2/). The full reference results, provenance, verification report, prediction arrays, environment pins and replay implementation are distributed together through Zenodo; the repository summary is not a substitute for those files.

- Latest version DOI: https://doi.org/10.5281/zenodo.24964482
- Original version DOI: https://doi.org/10.5281/zenodo.24948829
- All-versions DOI: https://doi.org/10.5281/zenodo.24948828

Additional development analyses are exploratory; the external benchmark was previously examined. Synthetic positive controls measure instrument sensitivity, not real-world semantic reasoning. Statistical replay is not end-to-end retraining.

## Results and verification

Aggregate performance tables and statistical contrasts are available in [`results/`](results/). The metadata-only archive was verified by statistical replay in the original computing environment: all four performance tables, five primary contrasts, component-bootstrap weights and 50,000 bootstrap contrast values were reproduced exactly. The verification records also document AST parser smoke tests across six languages and DFG extraction smoke tests across four languages.

## License and upstream resources

See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md) for software licensing and upstream resource information. Bundled third-party parser code retains its original license notices.
