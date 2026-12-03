# T5 v1.1 XL

T5 v1.1 XL reconstructs spans marked by numbered sentinel tokens. The A100 run loaded the original PyTorch weights in FP32 and used greedy decoding with a 128-token limit. [Checkpoint and tokenizer](https://huggingface.co/google/t5-v1_1-xl/tree/e827710dfd12562d3ef5ea28853b2d0b31859bc6)

```sh
bash tianyi/models/t5_v11_xl/run.sh --text 'The capital of France is <extra_id_0>.'
```

On 100 WikiText-103 raw test rows, the model scored **1.0182219732648945 nats per target token**. With the reference prefix supplied at every step, its top prediction matched 2,245 of 2,905 target tokens. [Data and evaluation](../../../evaluation/wikitext_span_nll/README.md)

```sh
python3 evaluation/wikitext_span_nll/evaluate.py --model t5_v11_xl
```
