# Granite WxC Downscaling on MetaX C500

IBM's Granite WxC UNET increases the spatial resolution of ECCC wind
forecasts by a factor of eight. It writes eastward (UUWE) and northward
(VVSN) wind fields in metres per second to a NumPy file.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE`. Download a regridded GDPS forecast from
[ECCC](https://hpfx.collab.science.gc.ca/~snow000/hrdps_domain/gdps_regridded/)
into `outputs/`. Keep the original filename because it supplies the time
features. The launcher downloads the [weights, scalers and static grid](https://huggingface.co/ibm-granite/granite-geospatial-wxc-downscaling).

```sh
bash tianyi/platforms/MUXI_C500/granite_wxc/run.sh \
  --input /outputs/2022072900_000.nc --output /outputs/wind.npy
```

## Evaluation

The [ECCC wind evaluation](../../../../evaluation/eccc_wind/README.md)
uses the first 100 official test pairs and reports RMSE for each component.
The full run downloads about 155 GB, one pair at a time.

```sh
python3 -m evaluation.eccc_wind.evaluate_MUXIC500 --model granite_wxc
```
