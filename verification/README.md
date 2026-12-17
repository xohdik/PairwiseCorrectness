# Verification records

The [statistical record](reproduction_verification.json) covers 37 sets of frozen predictions and 50,000 bootstrap values on the study server. The [parser record](parser_verification.json) covers imports and example data-flow graphs. These files describe different checks.

To verify the current checkout use `python benchmark.py`. To recompute Table 2 on a CPU use `python benchmark.py replay`. The [reproduction guide](../reproduction/README.md) explains how to interpret each result.
