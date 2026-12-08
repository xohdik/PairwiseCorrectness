# PairwiseCorrectness

Research implementation for **Evaluation Leakage and Predictive Signals in Pairwise Judge-Acceptance Ranking: A Multilingual Empirical Study.**

The study examines evaluation leakage, pretrained representations, specification correspondence and graph structure in multilingual pairwise judge-acceptance ranking (relative ranking of accepted and wrong-answer implementations, not a correctness guarantee).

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

The [statistical reproduction archive](https://doi.org/10.5281/zenodo.24976475) contains confirmatory, supplementary and follow-up numerical evidence, including frozen predictions, reference results, bootstrap arrays and replay implementations for the first two archives.

### Confirmatory analysis

Download and extract `PairwiseCorrectness_Statistical_Artifacts.tar.gz` from the archive. From the extracted directory, using Python 3.9.25:

```bash
python -m pip install -r requirements.txt
sha256sum -c MANIFEST.sha256
bash reproduce.sh /path/to/new/output
```

The archive contains 156,200 pair-list records across four reuse regimes, partition assignments, held-out labels and 253,395 frozen predictions. The replay reproduced the four performance tables, five primary contrasts, component-bootstrap weights and 50,000 bootstrap contrast values exactly in the study computing environment.

### Supplementary analyses

Download and extract `PairwiseCorrectness_Supplementary_Artifacts.tar.gz` from the same deposit. In the extracted `revision_supplement` directory, use the Python version specified in `environment.json`:

```bash
python -m pip install -r requirements.txt
sha256sum -c MANIFEST.sha256
python reproduce_revision.py /path/to/new/output
```

Alternatively, after installing the archive's pinned dependencies, use the [archive replay launcher](reproduction/replay_revision_archive.sh) with the downloaded archive and a new output directory. The launcher verifies the archive SHA-256 and internal manifest.

The supplementary evidence covers component concentration, submitter overlap, lexical shortcut controls, five random encoder initializations, nine primary-model external-transfer runs and twelve synthetic instrument-sensitivity runs. Statistical replay verified 281 numerical checks in the study computing environment, including after archive extraction.

Both replay commands require an output directory that does not exist and is outside the extracted archive. Statistical replay recalculates metrics and uncertainty intervals from recorded predictions; it does not retrain models or regenerate predictions. Some descriptive diagnostics are provided as aggregate evidence.

## Archive scope and provenance

The consolidated deposit also includes `PairwiseCorrectness_Followup_Artifacts.tar.gz` (SHA-256 `a1ed233c72c5edad9a11dec5c87c861451eac95d12c1c049e6a4729b642f4e17`). It contains 23 frozen prediction sets (181,815 predictions), held-out labels, integer component indices, shared bootstrap arrays, collision flags, 3,252 instruction-model observations, matched baseline scores and reference results. All ten primary follow-up contrasts, five collision-sensitivity contrasts, three instruction-model evaluations and four matched baselines passed statistical replay on the study server before numerical export. The follow-up archive includes a checksum manifest and numerical inputs but no standalone follow-up replay script. Full end-to-end retraining, inference reproduction and independent-machine reproduction are not claimed. Original extraction paths and replay script names are preserved for compatibility. Retain the dataset license notice.

The latest manuscript's [submitter and style aggregate tables](results/supplementary/README.md#retrospective-submitter-and-style-interventions) and [LLM protocol notes](experiments/llm_protocol/README.md) are also available here. These tables are manuscript numerical exports; the associated frozen numerical evidence is in the follow-up archive.

## Results and verification

Aggregate performance tables and statistical contrasts are available in [results](results/), including the [supplementary findings](results/supplementary/README.md). Development analyses are exploratory, and the external benchmark was examined during development. Synthetic positive controls measure instrument sensitivity rather than real-world semantic reasoning.

The verification records also document AST parser smoke tests across six languages and DFG extraction smoke tests across four languages.

## License and upstream resources

See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md) for software licensing and upstream resource information. Bundled third-party parser code retains its applicable license notices.
