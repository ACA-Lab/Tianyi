# Qwen3-8B on MLU590

Qwen3-8B scores a candidate continuation with the public BF16 checkpoint. The MMLU run uses a 4,096-token context, the checkpoint's chat template with thinking disabled, and five examples as separate turns. The same 57 subjects and development examples are used on A100. [Checkpoint](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)

```sh
bash tianyi/platforms/MLU_590/qwen3_8b/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

The evaluation downloads the pinned MMLU dataset and writes the weighted accuracy and per-question logs. [MMLU protocol](../../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate_MLU590.py --model qwen3_8b
```
