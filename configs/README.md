# Study design

The [sampling protocol](protocol_v1.json) uses seed 42. The [screening rules](../results/solution_reuse/README.md#screening-rule) give 7,810 eligible problem–language groups. Each group supplies five pairs at each reuse limit. The four constructions share submissions.

| Analysis | Pairs per limit | Role |
|---|---:|---|
| Training and validation | 31,145 | Split comparisons and solution exposure experiments |
| Reserved fold 0 at limit 1 | 7,905 | Five prespecified test comparisons |

The [test protocol template](protocol_confirmatory.template.json) records the design before checkpoint selection. For Scratch-GAT, a pre-test amendment specifies left candidates followed by right candidates in each batch. The [validation sweep](../experiments/scratch_graph_sweep_v2.py) selected a hidden dimension of 64 and a learning rate of 0.0003 for both Java and Python. Use the [validation results](../results/solution_reuse/scratch_graph_summary.json) for these settings. Checkpoint selection preceded test encoding. The test partition and five primary contrasts were fixed throughout.

The [test scores](../results/confirmatory/per_seed_metrics.csv) record model and seed. The [primary contrasts](../results/confirmatory/primary_contrasts.csv) use 10,000 shared component bootstrap draws. The Table 2 analysis uses different pairs and 2,000 draws.
