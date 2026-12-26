# GigaTIME Test Pairs

The evaluator downloads the author's 50 paired H&E and COMET patches and measures the Pearson correlation of positive-pixel counts in nonoverlapping 8 × 8 blocks. It averages finite correlations over 21 markers, excluding the two background channels. Constant count vectors have undefined correlation. [Author test data](https://github.com/prov-gigatime/GigaTIME/tree/acc49b2567fd15ce95b5a82caaab5f0a295b88f7#sample-test-data)

```sh
python3 -m evaluation.gigatime.evaluate
python3 -m evaluation.gigatime.evaluate_MUXIC500
```

For C500, set `MUXI_RENDER_DEVICE` before running the evaluator. It writes predictions and `metrics.json` under `outputs/gigatime/muxic500`. [C500 inference](../../tianyi/platforms/MUXI_C500/gigatime/README.md)
