# LLM-jp 3 1.8B

Score a continuation with the pinned language model on one A100. The archived harness used BF16, a fast tokenizer and a context limit of 4,096 tokens. [Model weights and tokenizer](https://huggingface.co/llm-jp/llm-jp-3-1.8b/tree/60acda32e07c72b82ce5a73d60b21b3d65e0c810)

```sh
bash tianyi/models/llm_jp_3_1_8b/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

The base model receives the five examples as plain text. The full MMLU five-shot run answered **3,474/14,042** questions correctly across 57 subjects, for a weighted accuracy of **0.247401**. [Dataset and scoring](../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate.py --model llm_jp_3_1_8b
```
