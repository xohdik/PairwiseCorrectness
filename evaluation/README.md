# Program overlap checks

For a CSV of program hashes use the [benchmark audit](../examples/README.md). This compares exact hashes across both candidate positions.

For source-level analysis, [normalized overlap](audit_normalized_overlap.py) tokenizes submissions and [near-duplicate search](audit_near_duplicates.py) checks similarity. Run their built-in examples from the repository root with Pygments installed.

~~~bash
python evaluation/audit_normalized_overlap.py --self-test
python evaluation/audit_near_duplicates.py --self-test
~~~

These tests check lexer behavior and compare the search procedure with exhaustive matching. Recounting the study exclusions requires the saved lexical records described in the [input guide](../reproduction/donors/README.md).
