# Instruction-model evaluation protocol

We selected 300 validation pairs. Of these, 271 fit within 4,096 tokens in both orders, with and without the description, across all three models. We used no truncation. The four conditions per pair and three models give 3,252 observations.

- DeepSeek-Coder-1.3B-Instruct and DeepSeek-Coder-6.7B-Instruct used FP16.
- Qwen2.5-Coder-1.5B-Instruct used FP32 because FP16 produced nonfinite values.
- Qwen2.5-Coder-7B-Instruct did not meet hardware requirements for FP32 and was excluded before pair evaluation.

The [prompt template](llm_prompt_template.txt) uses the native chat format with one user message. The code-only condition sets the specification to `Not provided.`. We used eager attention and the next-token logits for A and B. For d = logit(B) − logit(A), the score is (d_AB − d_BA)/2. No held-out pairs entered this analysis.

The [FP16 driver](../evaluate_three_llms.py) and [FP32 driver](../evaluate_four_llms_fp32_recovery.py) implement separate inference settings. Neither alone reproduces the mixed-precision evaluation. The follow-up archive records observations for statistical analysis. End-to-end inference requires the task inputs and model weights.
