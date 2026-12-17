# Pair construction and training utilities

For the six-language benchmark use the [study design](../configs/README.md) and the [matched solution runner](../reproduction/donors/README.md). For a new dataset start with the [pair audit](../examples/README.md).

The scripts in this directory support separate pair construction, model training and ablation workflows. They use their own input layouts and split definitions. In particular, [pair-level cross-validation](train_pair_folds.py) can place similar programs in different folds. It is included for studying this risk and does not generate the component-separated test results.
