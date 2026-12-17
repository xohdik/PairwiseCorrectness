# Execution environment

The [container specification](container/Dockerfile) lists the language runtimes used for execution checks. It takes a base image as a build argument. The [execution feasibility analysis](../experiments/audit_execution_feasibility.py) and [sample semantics analysis](../experiments/audit_sample_semantics.py) address the coverage and meaning of published examples.

The split audit and Table 2 replay never execute submitted programs. The container specification alone does not isolate untrusted programs.
