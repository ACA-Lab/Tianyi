# Granite WxC on Ascend 910B

Save the [sample GDPS forecast](https://huggingface.co/ibm-granite/granite-geospatial-wxc-downscaling/resolve/7153a0260c482bdceb3b6edcae731321a04c8f3d/ECCC/data_sample/gdps_regridded/2022073100_020.nc) in `outputs/`. The launcher downloads the [IBM checkpoint, scalers and grid](https://huggingface.co/ibm-granite/granite-geospatial-wxc-downscaling) and writes the UUWE and VVSN wind fields in m/s.

```bash
bash tianyi/platforms/Ascend_910B/granite_wxc/run.sh \
  --input /outputs/2022073100_020.nc --output /outputs/wind.npy
```

Evaluation downloads the first 100 [ECCC](https://hpfx.collab.science.gc.ca/~snow000/hrdps_domain/) test pairs one at a time (about 155 GB total). Use `--score-only` to rescore saved predictions.

```bash
python3 -m evaluation.eccc_wind.evaluate_ascend910b --model granite_wxc
```
