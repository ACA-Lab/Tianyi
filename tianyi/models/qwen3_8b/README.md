# Qwen3-8B

Qwen3-8B scores a continuation in BF16 on one A100. The MMLU run used the checkpoint’s chat template with thinking disabled, a 4,096-token context and five development examples as separate turns. [Checkpoint and tokenizer](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

```sh
bash tianyi/models/qwen3_8b/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

The model answered **10,111 of 14,042** questions correctly across all 57 MMLU subjects (accuracy **0.720054**). [Data and scoring](../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate.py --model qwen3_8b
```
