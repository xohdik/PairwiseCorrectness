# Additional analyses

The table reports validation, transfer and synthetic controls. The final section describes the retrospective test analyses.

| Analysis | Result |
| --- | --- |
| Component concentration | Largest component: 3.67% of held-out pairs; pretraining advantage after excluding ten largest components: 4.33 percentage points |
| Submitter-only ranking | Validation macro-F1 0.5826 |
| Validation TF-IDF after submitter filtering vs matched sampling | -0.048 pp; nominal 95% component-bootstrap interval [-0.936, 0.872] pp |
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

The component bootstrap conditions on fitted models. It may miss dependencies between components that share submitters. The external comparison is exploratory. Synthetic controls measure sensitivity to planted signals. The graph control tests the prediction head and bypasses parsing.

See [dataset licenses](../../THIRD_PARTY.md) for upstream terms.

## Retrospective submitter and style interventions

In the retrospective comparison, removing test submitters from training and validation leaves 5,367 training and 1,379 validation pairs. Those two partitions still share 730 submitter IDs. All 7,905 previously examined test pairs remain. A prospective evaluation with all three partitions separated by submitter remains open. These held-out retrospective analyses use 7,905 pairs and 400 components, with 10,000 shared bootstrap draws and separate five-contrast Bonferroni families. They are not part of the earlier 281 supplementary replay checks.

- [Aggregate performance](submitter_style_aggregate.csv): purged, matched and normalized models; nominal 95% intervals.
- [Contrasts](submitter_style_contrasts.csv): macro-F1 differences in percentage points with adjusted 99% intervals; the collision-excluded population is a sensitivity analysis.
- [Language-specific scores](style_by_language.csv): unmasked and normalized inputs.
- [Secondary lexical comparison](style_secondary_lexical.json): nominal 95% intervals.

Pretrained minus random after submitter purging: +3.023 pp [1.709, 4.321]. After normalizing names, comments and whitespace: +2.492 pp [1.055, 3.983]. The intervals condition on the fitted models. Style transformations can change program behavior. On the study server, we recomputed ten primary follow-up contrasts and five collision-sensitivity contrasts from frozen predictions. This checkout includes summary tables only for these analyses.
