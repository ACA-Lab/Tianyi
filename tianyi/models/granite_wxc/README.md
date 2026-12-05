# Granite WxC Downscaling

Downscale ECCC GDPS eastward and northward wind forecasts by 8× on one A100 with CUDA 12.4. The [IBM Granite checkpoint](https://huggingface.co/ibm-granite/granite-geospatial-wxc-downscaling), scalers and static grid download from Hugging Face. Inference saves two wind fields in m/s, in UUWE then VVSN order.

```bash
tianyi/models/granite_wxc/run.sh --input /outputs/2022072900_000.nc --output /outputs/wind.npy
```

```bash
GPU_ID=0,1,2,3 python3 -m evaluation.eccc_wind.evaluate
```

The evaluation takes the first 100 of the 150 official ECCC test pairs in index order. Four A100 workers process full 1,280 × 2,528 grids with BF16 autocast. Each worker downloads one pair at a time from [ECCC](https://hpfx.collab.science.gc.ca/~snow000/hrdps_domain/) and keeps its predictions for scoring. The run transfers approximately 155 GB of NetCDF data.

The archived equal-sample mean RMSE was **1.0211749438152815 m/s** for UUWE and **1.080745423206018 m/s** for VVSN. The scorer also reports MAE, bias, spatial Pearson correlation and pixel-weighted RMSE. Use `--score-only` to score saved predictions against the same HRDPS targets.
