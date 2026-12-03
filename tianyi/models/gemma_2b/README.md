# Gemma 2B

The model requires access through its Hugging Face license. Score a continuation on one A100. The archived harness used BF16, a fast tokenizer and a context limit of 8,192 tokens. [Model weights and tokenizer](https://huggingface.co/google/gemma-2b/tree/9cf48e52b224239de00d483ec8eb84fb8d0f3a3a)

```sh
bash tianyi/models/gemma_2b/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

The base model receives the five examples as plain text. The full MMLU five-shot run answered **5,759/14,042** questions correctly across 57 subjects, for a weighted accuracy of **0.410127**. [Dataset and scoring](../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate.py --model gemma_2b
```
