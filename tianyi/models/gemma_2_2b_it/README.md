# Gemma 2 2B IT

Score a continuation with the pinned language model on one A100. The archived harness used BF16, a fast tokenizer and a context limit of 8,192 tokens. [Model weights and tokenizer](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it/tree/569d9809d0c8b6722d4d31b5a77a2ec7a400650a)

```sh
bash tianyi/models/gemma_2_2b_it/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

The tokenizer formats the five examples as successive user and assistant turns. The full MMLU five-shot run answered **8,090/14,042** questions correctly across 57 subjects, for a weighted accuracy of **0.576129**. [Dataset and scoring](../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate.py --model gemma_2_2b_it
```
