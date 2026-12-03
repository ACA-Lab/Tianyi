# UMT5 XXL

Reconstruct a span marked by `<extra_id_0>` using greedy decoding on one A100. The model runs in BF16 and generates up to 16 tokens per input. [Model and tokenizer](https://huggingface.co/google/umt5-xxl/tree/66cb9e7e85526fe440a945569e42c72fb6cbc0ad)

```sh
bash tianyi/models/umt5_xxl/run.sh --text 'The capital of France is <extra_id_0>.'
```

The six published PyTorch shards, their index and the tokenizer match the files used by the archived run.

On the 100-example WikiText-103 probe, UMT5 XXL recovered **32/100** three-token spans exactly. Token edit distance totaled 216 over 300 target tokens. [Dataset and scoring](../../../evaluation/wikitext_span/README.md)

```sh
python3 evaluation/wikitext_span/evaluate.py --model umt5_xxl
```
