# WikiText-103 byte-span reconstruction

The benchmark samples 100 examples from the WikiText-103 v1 **test** split. Eligible rows have at least 20 UTF-8 bytes after stripping whitespace. Seed 42 selects the rows without replacement. Each input is truncated to 512 byte tokens and exactly 20 consecutive tokens are masked using seed 42 plus the sample position. [WikiText data and license](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)

The scorer allows 28 greedy output tokens and compares the reconstructed span with its 20 reference bytes. It reports exact match, total byte edit distance divided by 2,000, and the fraction of outputs containing the opening sentinel. When the sentinel is missing, scoring starts after the decoder’s initial padding token. [Shared extraction and edit-distance code](../wikitext_span/score.py)

```sh
python3 evaluation/wikitext_byte/evaluate.py --model byt5_small
```

## MetaX C500

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the same test split and runs the same scorer as A100. It writes per-sample predictions and aggregate metrics under `outputs/byt5_small/wikitext_byte` by default. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.wikitext_byte.evaluate_MUXIC500
```
