# ECCC wind downscaling

The evaluator takes rows 0–99 from the [official test index](https://huggingface.co/ibm-granite/granite-geospatial-wxc-downscaling/tree/7153a0260c482bdceb3b6edcae731321a04c8f3d/ECCC/indices/all_data).
It downloads each GDPS forecast and its HRDPS target from [ECCC](https://hpfx.collab.science.gc.ca/~snow000/hrdps_domain/)
and removes the pair after scoring. Expect about 155 GB of data transfer.
Both platforms use FP32 weights, BF16 autocast and seeds 42–141.

## A100

Follow the [A100 setup](../../tianyi/models/granite_wxc/README.md).
The four workers process interleaved test rows.

```sh
GPU_ID=0,1,2,3 python3 -m evaluation.eccc_wind.evaluate
```

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/granite_wxc/README.md#inference).
One C500 processes the same rows in order. Results go to
`outputs/granite_wxc/eccc_wind_muxic500/metrics.json`. Add `--score-only`
to download the targets again and score saved predictions on CPU.

```sh
python3 -m evaluation.eccc_wind.evaluate_MUXIC500 --model granite_wxc
```

## Results

Each score is the mean of 100 full-grid RMSE values. Each 1,280 × 2,528
grid has equal weight. The report also includes pixel-weighted RMSE, MAE,
bias and spatial Pearson correlation.

| Wind component | A100 (m/s) | C500 (m/s) |
| --- | ---: | ---: |
| UUWE | 1.021175 | 1.023526 |
| VVSN | 1.080745 | 1.085617 |
