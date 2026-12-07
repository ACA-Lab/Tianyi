# UMT5 XXL on MLU590

UMT5 XXL is Google's multilingual text-to-text model. This example uses its span denoising objective to fill gaps marked with `<extra_id_0>`. The script downloads the same Hugging Face model and tokenizer files as A100 and loads the model in BF16.

## Inference

```bash
bash tianyi/platforms/MLU_590/umt5_xxl/run.sh --text 'La capitale de la France est <extra_id_0>.'
```

## Evaluation

```bash
python3 evaluation/wikitext_span/evaluate_MLU590.py --model umt5_xxl
```

The evaluator reconstructs one three-token span in each of 100 WikiText-103 test rows. It writes exact match, token error rate and per-sample predictions to `outputs/wikitext_span_MLU590/umt5_xxl`.
