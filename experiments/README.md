# Experiment guide

For a CPU replay of Table 2 run `python benchmark.py replay` from the repository root. The [training guide](../reproduction/donors/README.md) lists the required inputs for generating predictions.

| Question | Implementation |
|---|---|
| How does the split change the score? | [Natural splits](natural_split_pilot.py) and [neural comparisons](natural_neural_pilot.py) |
| How does exposure affect fixed targets? | [Lexical](controlled_leakage_pilot.py), [neural](neural_leakage_pilot.py) and [graph](graph_leakage_pilot.py) experiments |
| Does the exact solution matter? | [Nearest alternative](matched_donor_pilot.py) and [three donor selections](../reproduction/donors/run.py) |
| How are checkpoints selected? | [Scratch-GAT validation](scratch_graph_sweep_v2.py) and [test protocol](../configs/README.md) |
| How do instruction models respond to candidate order? | [Prompt and scoring protocol](llm_protocol/README.md) |
