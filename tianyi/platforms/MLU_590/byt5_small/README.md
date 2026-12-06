# ByT5 Small on MLU590

ByT5 Small reconstructs missing text spans from byte tokens. The port uses the same checkpoint, BF16 precision and greedy decoding as the A100 run. [Model and tokenizer](https://huggingface.co/google/byt5-small/tree/68377bdc18a2ffec8a0533fef03b1c513a4dd49d)

## Inference

With the shared MLU590 image, pass text with the missing span marked as `<extra_id_0>`.

```sh
bash tianyi/platforms/MLU_590/byt5_small/run.sh --text 'The capital of France is <extra_id_0>.'
```

## Evaluation

The WikiText-103 probe masks 20 bytes in each of 100 test examples. The archived MLU590 run recovered 0 spans exactly and recorded a byte error rate of **1.1305**. The A100 run also recovered 0 spans exactly. [Dataset and scoring](../../../../evaluation/wikitext_byte/README.md)

```sh
python3 evaluation/wikitext_byte/evaluate_MLU590.py --model byt5_small
```
