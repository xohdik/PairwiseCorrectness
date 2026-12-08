# Supplementary evidence

Published archive: https://doi.org/10.5281/zenodo.24976475

Supplement SHA-256: `2b58a73504b4042c192fa6ccefc4c304fdd21d1cc628772ff3ed9e1ea4b60779`.

The following selected values summarize the verified experiment outputs. Exact reference results, prediction arrays and replay code are in the published supplementary archive.

| Analysis | Result |
| --- | --- |
| Component concentration | Largest component: 3.67% of held-out pairs; pretraining advantage after excluding ten largest components: 4.33 percentage points |
| Submitter-only ranking | Validation macro-F1 0.5826 |
| Submitter-disjoint vs matched TF-IDF | -0.048 pp; nominal 95% component-bootstrap interval [-0.936, 0.872] pp |
| Unmasked TF-IDF | Validation macro-F1 0.616748 |
| Identifier-masked TF-IDF | 0.616479 |
| Identifier/comment-masked TF-IDF | 0.616140 |
| Whitespace-only | 0.548640 |
| Length-only | 0.499908 |
| Five random encoders | Mean macro-F1 0.572316; sample SD 0.002312 |
| Pretrained M1 | Validation macro-F1 0.620792; advantage over random mean 4.848 pp; nominal 95% interval [3.640, 6.035] pp |
| M1 external transfer | Four-language CodeNet validation 0.617142; HumanEvalFix 0.561832 |
| XTrue external transfer | 0.614251 to 0.551942 |
| G-AST external transfer | 0.616045 to 0.549711 |
| Synthetic specification control | XTrue 100% accuracy; M1 50% |
| Synthetic graph control | G-AST 100% accuracy; G-Seq 50% near-tie-neutral accuracy |

There were 25 additional model fits (nine lexical, four random-encoder heads, twelve synthetic heads) and nine additional external inference runs (5,904 predictions). The confirmatory evaluation uses 7,905 held-out pairs.

All 281 supplementary statistical verification checks passed in the study computing environment, including replay after archive extraction. The supplementary replay verifies submitter, lexical and random-encoder metrics and selected contrasts, external transfer metrics and intervals, and synthetic-control metrics. Descriptive component diagnostics and some subgroup and training-composition summaries are provided as aggregate evidence rather than independently replayed.

Interpretation: development analyses are exploratory; component-bootstrap intervals are conditional on fitted models and do not account for every cross-component submitter dependency. The external comparison is descriptive and uses a benchmark examined during development. Synthetic controls establish instrument sensitivity on the planted tasks, not semantic understanding on CodeNet. The graph control tests the prediction head, not AST extraction fidelity.

Underlying dataset rights and license terms remain those of the upstream providers; see the dataset license notice in the published archive.

## Retrospective submitter and style interventions

The following files are byte-identical numerical exports from the current manuscript source. These held-out retrospective analyses use 7,905 pairs and 400 components, with 10,000 shared bootstrap draws and separate five-contrast Bonferroni families. They are not part of the earlier 281 supplementary replay checks.

- [Aggregate performance](submitter_style_aggregate.csv): purged, matched and normalized models; nominal 95% intervals.
- [Contrasts](submitter_style_contrasts.csv): macro-F1 differences in percentage points with adjusted 99% intervals; the collision-excluded population is a sensitivity analysis.
- [Language-specific scores](style_by_language.csv): unmasked and normalized inputs.
- [Secondary lexical comparison](style_secondary_lexical.json): nominal 95% intervals.

Pretrained minus random after submitter purging: +3.023 pp [1.709, 4.321]. After style suppression: +2.492 pp [1.055, 3.983]. The intervals are conditional on fitted models; the style transformation is not semantics-preserving. The consolidated deposit includes the follow-up numerical archive with 181,815 frozen predictions, held-out labels, bootstrap arrays, collision flags, reference statistics and source fingerprints. All ten primary follow-up contrasts and five collision-sensitivity contrasts were reproduced from frozen predictions on the study server before export. The archive does not include a standalone follow-up replay script or raw source data.
