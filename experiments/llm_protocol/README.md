# Instruction-model evaluation protocol

This note summarizes the final manuscript diagnostic; it is not the original machine-generated run manifest.

- 300 selected development pairs; 271 common eligible pairs across the three retained models.
- Four conditions per pair: code_AB, code_BA, spec_AB, spec_BA; 3,252 inference observations.
- Maximum input length 4,096 tokens; common overlength exclusion, no truncation.
- Qwen2.5-Coder-1.5B-Instruct: FP32 following nonfinite FP16 preflight.
- DeepSeek-Coder-1.3B-Instruct and DeepSeek-Coder-6.7B-Instruct: FP16.
- Qwen2.5-Coder-7B-Instruct: excluded following distributed FP32 hardware preflight failure, before completed pair evaluation.
- Native chat templates, user-only message, eager attention, conditional next-token A/B logits; no generation or fine-tuning. Code-only specification value: exactly `Not provided.`.
- Orientation-corrected margin: (d_AB - d_BA)/2, where d = logit_B - logit_A.
- No held-out test evaluation.

[Exact prompt template](llm_prompt_template.txt) is copied from the manuscript source.

## Historical implementations

The existing scripts are retained unchanged for provenance. [Four-model FP16](../evaluate_four_llms.py), [three-model comparison with FP16 inference](../evaluate_three_llms.py), [four-model FP32 recovery](../evaluate_four_llms_fp32_recovery.py), and [earlier specification evaluation](../evaluate_llm_specification.py) must not be treated individually as the exact final mixed-precision run. The original final task/observation JSONL records and run manifests were recovered on the study server. The three retained models' observations, orientation-corrected scores, matched baseline scores and contrasts were statistically replayed there. The consolidated [Zenodo deposit](https://doi.org/10.5281/zenodo.24976475) includes the numerical observations and protocol amendments, but not tokenized prompts, raw source or a standalone follow-up replay script. Exact inference regeneration is not certified. No reconstructed script is represented as the original executed implementation.
