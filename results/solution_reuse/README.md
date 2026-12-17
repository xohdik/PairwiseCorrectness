# Solution reuse and selection records

These files record the study tables and aggregate outputs. They support checks of reported values without distributing programs or submitter IDs.

| File | Interpretation |
|---|---|
| [natural_partitions.csv](natural_partitions.csv) | TF-IDF scores for three split rules at four reuse limits. Exposure columns contain proportions. |
| [leakage_response.csv](leakage_response.csv) | Macro-F1 at five donor coverage levels. Multiply changes by 100 for percentage points. |
| [matched_donor.csv](matched_donor.csv) | Exact minus alternative solution at full coverage. All 15 estimates and nominal 95% bounds use percentage points. |
| [scratch_graph_summary.json](scratch_graph_summary.json) | Corrected graph attention sweep. Select the highest mean validation macro-F1 per language. |
| [donor_robustness_summary.csv](donor_robustness_summary.csv) | Expanded experiment. All 45 estimates and nominal 95% bounds in Table 2, rounded to three decimals. |
| [graph_seed42.csv](graph_seed42.csv) | Original replay and refit at seed 42 with nearest matches, rounded to five decimals in percentage points. |

## Screening rule

1. [Candidate sampling](../../datasets/build_candidate_pool.py) orders submissions using SHA-256 and sampling seed 42. It decodes UTF-8 and trims outer whitespace before hashing. It screens duplicate hashes within each group, taking accepted submissions first.
2. Of 10,954 complete problem–language groups, 50 contain sources associated with both verdicts. The [matched-pair builder](../../datasets/build_matched_pairs.py) excludes them.
3. The [lexical audit](../../evaluation/audit_normalized_overlap.py) flags incomplete source reconstruction, lexer error tokens and empty filtered token sequences. It retains preprocessor tokens and drops ordinary comments and whitespace tokens. The [split reconstruction](../../splits/rebuild_clone_controlled_splits.py) checks 129 flagged records and writes unique problem–language keys.
4. [Protocol selection](../../splits/select_balanced_protocol.py) checks 10,904 inputs, 99 excluded keys and 10,805 retained groups. At five pairs per group this gives 54,025 code-only pairs per reuse limit. Additional description, length and rendering requirements yield 7,810 primary groups and 39,050 pairs per limit.

## Original matched comparison

For each reuse limit of 2, 3 or 5, [the donor experiment](../../experiments/matched_donor_pilot.py) fixes 1,250 targets. The alternative must come from the same problem and language. Its source hash cannot match any target program or the donor's wrong answer. Among eligible alternatives, the script minimizes the absolute log ratio of the two accepted programs' token counts. It breaks ties by a hash with seed 2026. Token counts include special tokens.

The original neural heads use seed 42. The 2,000 paired component bootstrap draws use seed 2026. The nominal intervals condition on the selected donors and fitted models. They do not include variation over new donor choices or training seeds. The 15 comparisons share data, and their intervals have no multiple-comparison adjustment. The reserved test set is excluded.

## Expanded matched comparison

For each group the nearest match uses the original rule. Two further selections use a hash of problem, language and draw seed (17 or 97) to choose one of the two closest eligible alternatives. They change 623 and 606 of the 1,250 nearest choices, respectively, at each reuse limit. The donor draws share programs. They do not represent arbitrary donor selection.

We refit the exact condition and each of the three alternative conditions at each limit. TF-IDF uses seed 42. M1, XTrue, G-AST and G-Seq each use seeds 42, 123 and 456. The 156 fits comprise 12 lexical and 144 neural fits. For a given model, limit and training seed, all three contrasts use the same exact fit. The 117 individual contrasts comprise nine lexical and 108 neural differences. The study-server replay checked these and 36 neural mean rows against saved predictions. All 117 differences were positive.

The summary reports one TF-IDF estimate and one mean for each neural model per limit and selection. Within each of 2,000 shared component resamples, we take the mean of the paired neural differences. All 45 nominal intervals exclude zero. They share data and fitted models, have no adjustment for multiple comparisons and do not measure uncertainty over new training seeds or donor choices.

## Graph refits

The six original estimates recomputed from predictions agree with the original table to rounding precision. The corresponding refits differ by up to 2.01 points in absolute value. This maximum compares the two seed-42 runs using the same nearest-match rule. Comparing a three-seed mean to a single seed answers a different question.

The 12 original and 72 expanded graph fits each used a consistent pair of script versions within their respective runs. We reconstructed both original script hashes by removing the import added for path configuration and restoring the fixed audit directory in place of the PAIRWISE_AUDIT_ROOT lookup. All function and class definitions in both files are unchanged. The two pairs of hashes are recorded in the [audit script](../../reproduction/donors/audit_donor_runs.py).

The target identities and order, donor manifest hashes, graph cache summary hashes and compared hyperparameters also match. These checks explain the file checksum differences. The available records do not isolate the cause of the score differences. Both estimates are retained. The expanded summary uses the new fits consistently.
