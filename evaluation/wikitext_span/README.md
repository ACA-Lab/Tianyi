# WikiText-103 span reconstruction

The benchmark reads the tokenized WikiText-103 v1 test split by Stephen Merity and contributors (CC BY-SA 4.0). It strips whitespace, truncates each row to 512 model tokens, and keeps rows with at least 20 tokens. Python’s random sampler selects 100 eligible rows with seed 42 and sorts them by source row. Tokenization determines the eligible set for each model. [Dataset and license](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)

Each example masks three adjacent tokens with `<extra_id_0>`; its corruption seed is 42 plus the zero-based sample position. Greedy generation uses one beam and at most 16 new tokens. The scorer extracts the first reconstructed span and reports the fraction matching all three reference tokens, total token edit distance divided by 300, and the frequency of the opening sentinel. The per-example file records the source row, mask, target and prediction. Pretraining overlap with WikiText is unknown.

```sh
python3 evaluation/wikitext_span/evaluate.py --model t5_v11_xxl
```

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 launcher uses the same test split, mask seeds and scorer as the A100 launcher. The default output directory is `outputs/<model>/wikitext_span`. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.wikitext_span.evaluate_MUXIC500 --model t5_v11_xxl
python3 -m evaluation.wikitext_span.evaluate_MUXIC500 --model umt5_xxl
```
