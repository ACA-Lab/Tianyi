# ByT5 Small on MetaX C500

ByT5 Small is Google's byte-level encoder-decoder model. It can fill in missing text marked by a sentinel such as `<extra_id_0>`. The runner downloads the public model and tokenizer. It uses BF16 and greedy decoding with up to 28 new tokens, as in the A100 reference. [Model and tokenizer](https://huggingface.co/google/byt5-small/tree/68377bdc18a2ffec8a0533fef03b1c513a4dd49d)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Run the following command from the repository root. The decoded span is printed to standard output. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/byt5_small/run.sh --text 'The capital of France is <extra_id_0>.'
```

The evaluation masks one 20-byte span in each of 100 WikiText-103 test rows. Both archived runs recovered 0/100 spans exactly. Byte error rate was 1.1325 on C500 and 1.1300 on A100. [Data and scoring](../../../../evaluation/wikitext_byte/README.md)

```sh
python3 -m evaluation.wikitext_byte.evaluate_MUXIC500
```
