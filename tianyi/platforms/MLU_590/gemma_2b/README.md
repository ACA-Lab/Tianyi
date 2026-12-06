# Gemma 2B on MLU590

Gemma 2B is a base language model. This launcher scores the log likelihood of a continuation using BF16 and the same fast tokenizer and 8,192-token context limit as A100. The checkpoint requires access under the Hugging Face license. [Model weights and tokenizer](https://huggingface.co/google/gemma-2b/tree/9cf48e52b224239de00d483ec8eb84fb8d0f3a3a)

## Inference

With the shared MLU590 image and a Hugging Face token that has access to the model, run from the repository root.

```sh
bash tianyi/platforms/MLU_590/gemma_2b/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

The five-shot MMLU evaluation uses plain-text examples across all 57 subjects. The archived MLU590 run answered **5,754 of 14,042** questions correctly (**40.9771%**). [Dataset and scoring](../../../../evaluation/mmlu/README.md)

```sh
python3 evaluation/mmlu/evaluate_MLU590.py --model gemma_2b
```
