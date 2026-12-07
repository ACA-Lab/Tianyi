# Gemma 2 2B IT

Gemma 2 2B IT is an instruction-tuned language model. This entry scores a
continuation using BF16, the model's fast tokenizer and an 8,192-token
context limit. [Checkpoint and tokenizer](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it/tree/569d9809d0c8b6722d4d31b5a77a2ec7a400650a)

## Inference

Run from the repository root with the shared MLU590 image.

```sh
bash tianyi/platforms/MLU_590/gemma_2_2b_it/run.sh --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

```sh
python3 evaluation/mmlu/evaluate_MLU590.py --model gemma_2_2b_it
```

MMLU uses the tokenizer's chat template to format the five examples as user
and assistant turns. The archived MLU run answered 8,073 of 14,042 questions
correctly across 57 subjects. [Dataset and scoring](../../../../evaluation/mmlu/README.md)
