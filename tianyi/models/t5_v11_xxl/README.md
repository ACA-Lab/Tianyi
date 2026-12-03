# T5 v1.1 XXL

Reconstruct a span marked by `<extra_id_0>` using greedy decoding on one A100. The model runs in BF16 and generates up to 16 tokens per input. [Model and tokenizer](https://huggingface.co/google/t5-v1_1-xxl/tree/3db67ab1af984cf10548a73467f0e5bca2aaaeb2)

```sh
bash tianyi/models/t5_v11_xxl/run.sh --text 'The capital of France is <extra_id_0>.'
```

On the 100-example WikiText-103 probe, T5 v1.1 XXL recovered **33/100** three-token spans exactly. Token edit distance totaled 214 over 300 target tokens. [Dataset and scoring](../../../evaluation/wikitext_span/README.md)

```sh
python3 evaluation/wikitext_span/evaluate.py --model t5_v11_xxl
```
