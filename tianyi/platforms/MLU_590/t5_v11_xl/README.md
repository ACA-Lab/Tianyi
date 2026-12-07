# T5 v1.1 XL on MLU590

Google's T5 v1.1 XL is an encoder-decoder model pretrained to reconstruct missing text spans. It fills spans marked with sentinels such as `<extra_id_0>`. The MLU entry point uses the same FP32 checkpoint and tokenizer as A100 and downloads them from Hugging Face on first use.

## Inference

```bash
bash tianyi/platforms/MLU_590/t5_v11_xl/run.sh --text 'The capital of France is <extra_id_0>.'
```

## Evaluation

```bash
python3 evaluation/wikitext_span_nll/evaluate_MLU590.py --model t5_v11_xl
```

The evaluator masks spans in the first 100 eligible WikiText-103 raw test rows using the same seeds as A100. It writes teacher-forced token NLL, perplexity, token accuracy and per-sample predictions to `outputs/wikitext_span_nll_MLU590`.
