# Audit a pairwise benchmark

The [example CSV](pairs.csv) uses short symbols for readability. For a real audit, compute a stable SHA-256 digest for each program using the same preprocessing in every partition. A submission ID detects a repeated submission, but can miss copies stored under other IDs. Never rely on Python’s process-specific hash function.

| Column | Meaning |
|---|---|
| split | `train`, optional `validation`, or `test` |
| problem_id | Stable task identifier across splits |
| left_hash, right_hash | Distinct program hashes in display order |
| label | 0 if the left program was accepted, 1 if the right program was accepted |

Run from the repository root. Identifiers are case sensitive. Each input row counts once.

~~~bash
python benchmark.py audit examples/pairs.csv
~~~

The example has four test pairs. Program `a` moves from the left in training to the right in testing. Program `f` moves from the right in validation to the left in testing. The train-to-test audit counts one exposed pair. Including validation increases this to two. No complete pair repeats.

Each report uses the target partition as its denominator. Divide each count by `target_pairs` to get a proportion.

- `problem_seen` counts pairs whose task appeared in the source partition.
- `accepted_seen` and `wrong_seen` count pairs in which the corresponding target program appeared on either side of a source pair.
- `either_seen` counts pairs with at least one exposed program. `both_seen` requires both programs, possibly in different source pairs. `pair_seen` requires the same two programs together, in either order.

For a benchmark intended to measure generalization to unseen programs, group pairs linked through shared programs before assigning splits. Repeat the audit with `python benchmark.py audit pairs.csv --strict`. Exit status 1 means program overlap, 0 means none, and 2 means invalid input. A shared problem alone does not trigger status 1. Group by problem as well when evaluating unseen tasks.

The check measures exact equality of the supplied hashes. It cannot establish semantic equivalence or submitter independence. The [normalized overlap audit](../evaluation/audit_normalized_overlap.py) and [near-duplicate audit](../evaluation/audit_near_duplicates.py) address different kinds of similarity using study-specific inputs.
