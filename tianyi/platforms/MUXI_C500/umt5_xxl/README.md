# UMT5 XXL on MetaX C500

UMT5 XXL is Google's multilingual encoder-decoder model for text generation and masked-span reconstruction. The runner downloads the six public weight shards and tokenizer used by the A100 reference. Both platforms reconstruct spans in BF16 with greedy decoding and up to 16 new tokens. [Model and tokenizer](https://huggingface.co/google/umt5-xxl/tree/66cb9e7e85526fe440a945569e42c72fb6cbc0ad)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Mark the missing span with `<extra_id_0>` and run this command from the repository root. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/umt5_xxl/run.sh --text 'The capital of France is <extra_id_0>.'
```

The evaluation masks three adjacent tokens in each of 100 English WikiText-103 test rows. The archived runs recovered 33 spans exactly on C500 and 32 on A100. Predictions and aggregate scores are saved in the evaluation output directory. [Data and scoring](../../../../evaluation/wikitext_span/README.md)

```sh
python3 -m evaluation.wikitext_span.evaluate_MUXIC500 --model umt5_xxl
```
