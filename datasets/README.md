# Build the study population

1. Use the [candidate pool builder](build_candidate_pool.py) with [Project CodeNet](https://github.com/IBM/Project_CodeNet). The task pairs one Accepted program with one Wrong Answer for the same problem and language.
2. The [pair builder](build_matched_pairs.py) applies the reuse limits. See the [screening totals](../results/solution_reuse/README.md#screening-rule) for exclusions and the [overlap audit](../evaluation/README.md) for duplicate checks.
3. The [description builder](build_specifications.py) and [eligibility checks](audit_eligibility.py) determine the inputs available to the rankers. The [split scripts](../splits/) group related pairs before assignment.

To audit an existing benchmark, use the [five-column CSV format](../examples/README.md). The Table 2 replay reads component counts directly and needs no source corpus.
