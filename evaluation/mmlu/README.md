# MMLU five-shot accuracy

EleutherAI’s evaluation harness scores four answer choices per question. The 57 subjects contribute 14,042 test questions. Each subject uses its five development examples in their original order. The overall accuracy weights subject results by test-set size. [MMLU data](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe) · [Pinned harness tasks](https://github.com/EleutherAI/lm-evaluation-harness/tree/d6de81643928d653435c431bae19945d41d32520/lm_eval/tasks/mmlu/default)

```sh
python3 evaluation/mmlu/evaluate.py --model gemma_2_2b_it
```

Each model config records its context length and chat-template settings. The harness uses BF16. Seeds default to 42. Qwen3-8B uses the recorded harness defaults of 0, 1234, 1234 and 1234. Batch size defaults to one. T5Gemma uses the recorded batch size of four. It writes all subject scores, the weighted group accuracy, and per-question JSONL logs beneath `outputs/<model>/mmlu`.

Llama 3.2 uses the date `17 Nov 2026` in its chat template on both platforms to reproduce the archived prompts.

Gemma 3 12B IT QAT runs five independent subject groups, each on one A100. The evaluator keeps separate harness logs per group and merges the correct answers across all questions into `shards-*/metrics.json`.

## MetaX C500

Build the shared C500 image and select a render node. The evaluator uses the same pinned harness and MMLU revision as A100 and saves the scores and per-question logs under `outputs/<model>/mmlu-muxic500/` by default. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model gemma_2_2b_it
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model gemma_2b
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model gemma_3_12b_it_qat
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model llm_jp_3_1_8b
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model llama_3_2_1b_instruct
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model qwen3_8b
python3 -m evaluation.mmlu.evaluate_MUXIC500 --model t5gemma_2b_ul2_it
```
