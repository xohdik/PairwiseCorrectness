# Select an environment

| Task | Dependencies |
|---|---|
| Check the tables or audit a pair CSV | Python 3.9 or later |
| Recompute Table 2 | Python and NumPy. The study used NumPy 1.26.4. |
| Replay the separate statistical archives | [Study Python version](python-version.txt) and [statistical packages](requirements-statistics.txt) |
| Inspect syntax trees | [Tree-sitter packages](requirements-parsers.txt) |
| Train neural rankers | [Training environment and caches](../reproduction/donors/README.md) |

Use separate environments for the pinned statistical and model training dependencies. The root requirements file covers additional experiment scripts. You can skip it for all three commands in the [quick start](../README.md#quick-start).
