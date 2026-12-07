# T5 v1.1 XXL on MLU590

T5 v1.1 XXL is Google's encoder-decoder model for text-to-text tasks. This example uses its span denoising objective to fill a gap marked with `<extra_id_0>`. It downloads the same Hugging Face checkpoint and tokenizer as A100, then loads the model in BF16.

## Inference

```bash
bash tianyi/platforms/MLU_590/t5_v11_xxl/run.sh --text 'The capital of France is <extra_id_0>.'
```

## Evaluation

```bash
python3 evaluation/wikitext_span/evaluate_MLU590.py --model t5_v11_xxl
```

The WikiText-103 test uses 100 fixed rows and masks one three-token span in each row. The evaluator writes exact match, token error rate and per-sample predictions to `outputs/wikitext_span_MLU590/t5_v11_xxl`.
