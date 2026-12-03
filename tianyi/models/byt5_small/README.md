# ByT5 Small

ByT5 reconstructs missing spans from byte-level input. The archived A100 run used BF16 and greedy decoding, with up to 28 new tokens. [Model and tokenizer](https://huggingface.co/google/byt5-small/tree/68377bdc18a2ffec8a0533fef03b1c513a4dd49d)

```sh
bash tianyi/models/byt5_small/run.sh --text 'The capital of France is <extra_id_0>.'
```

The model recovered **0/100** masked spans exactly and produced the opening sentinel on 0/100 outputs. The recovered sequences incurred 2,260 byte edits across 2,000 reference bytes, a byte error rate of **1.13**. [Data and scoring](../../../evaluation/wikitext_byte/README.md)

```sh
python3 evaluation/wikitext_byte/evaluate.py --model byt5_small
```
