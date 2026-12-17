# Granite WxC Downscaling on MLU590

[Granite WxC](https://huggingface.co/ibm-granite/granite-geospatial-wxc-downscaling) uses an 8× downscaling UNet to predict eastward and northward wind from a GDPS forecast. The MLU590 runner uses BF16 autocast and downloads the ECCC checkpoint, scalers and static grids from Hugging Face.

## Inference

Run from the repository root with the shared MLU590 image. Keep the ECCC filename intact because the model reads the forecast time from it.

```bash
mkdir -p outputs
curl -fL https://hpfx.collab.science.gc.ca/~snow000/hrdps_domain/gdps_regridded/2022072900_000.nc -o outputs/2022072900_000.nc
bash tianyi/platforms/MLU_590/granite_wxc/run.sh --input /outputs/2022072900_000.nc --output /outputs/wind.npy
```

The runner uses the bundled HRDPS sample for the output grid coordinates. The two arrays in `outputs/wind.npy` contain UUWE and VVSN in m/s, each on a 1,280 × 2,528 grid.

## Evaluation

```bash
python3 evaluation/eccc_wind/evaluate_MLU590.py --model granite_wxc
```

One card processes the first 100 official test pairs in order. The worker downloads about 155 GB from ECCC, keeping one NetCDF pair at a time. It saves the predictions and reports the mean of the 100 per-grid RMSE values for each wind component in `outputs/eccc_wind_mlu590/metrics.json`. Use `--score-only` to reuse saved predictions.
