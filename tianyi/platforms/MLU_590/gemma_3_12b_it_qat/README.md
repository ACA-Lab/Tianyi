# Gemma 3 12B IT QAT

This entry uses the unquantized checkpoint from Google's QAT release. It scores
text continuations in BF16 with the fast tokenizer and a 4,096-token context.
Accept the Hugging Face access terms and use an authorized token.
[Checkpoint and tokenizer](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized/tree/68f7ee4fbd59087436ada77ed2d62f373fdd4482)

## Inference

```bash
bash tianyi/platforms/MLU_590/gemma_3_12b_it_qat/run.sh \
  --prompt 'The capital of France is' --continuation ' Paris'
```

## Evaluation

```bash
python3 evaluation/mmlu/evaluate_MLU590.py --model gemma_3_12b_it_qat
```

The runner uses the checkpoint's chat template for the five-shot MMLU prompt.
The archived MLU590 run answered 10,182 of 14,042 questions correctly across
57 subjects. [Dataset and scoring](../../../../evaluation/mmlu/README.md)
