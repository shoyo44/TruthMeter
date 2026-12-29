# Colab T4 Batch Inference Contract

Heavy open-weight inference and NLI scoring run on **Colab T4** and write cached artifacts matching `truthmeter.schemas.GenerationRecord`. Sync exported JSONL or Parquet files into `data/cache/` locally (gitignored).

## Target Colab Workloads

1. `meta-llama/Llama-3.1-8B-Instruct` — text QA (`m=5` sampled answers, verbalized confidence, `P(True)`, `mean_logprob`).
2. `Qwen/Qwen2.5-VL-7B-Instruct` — multimodal VQA & ChartQA (`m=5` sampled answers, visual-textual conflict probe, `mean_logprob`).
3. `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` — batched `entailment_probs`, pairwise `pair_contradiction_probs`, and bidirectional-NLI `semantic_cluster_ids`.

## Required Fields per Record

`cache_key`, `dataset`, `split`, `model`, `query_id`, `seed`, `perturbation`, `group`, `draft_answer`, `sampled_answers`, `retrieval_scores`, `entailment_probs`, `pair_contradiction_probs`, `semantic_cluster_ids`, `verbalized_confidence`, `p_true`, `mean_logprob`, `prompt_tokens`, `completion_tokens`, `latency_ms`, `stage2_tokens`, `stage2_latency_ms`.
