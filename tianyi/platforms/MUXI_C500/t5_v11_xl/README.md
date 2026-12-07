# T5 v1.1 XL

T5 v1.1 XL reconstructs spans marked with numbered sentinel tokens. C500 and A100 use the same FP32 model and tokenizer, with greedy decoding and a 128-token limit. [Published weights and tokenizer](https://huggingface.co/google/t5-v1_1-xl/tree/e827710dfd12562d3ef5ea28853b2d0b31859bc6)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the weights from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/t5_v11_xl/run.sh --text 'The capital of France is <extra_id_0>.'
```

The separate evaluator scores 100 masked WikiText-103 rows. The archived C500 and A100 mean losses were 1.01822195 and 1.01822197 nats per target token, respectively. [Dataset and evaluation](../../../../evaluation/wikitext_span_nll/README.md)

```sh
python3 -m evaluation.wikitext_span_nll.evaluate_MUXIC500 --model t5_v11_xl
```
