# GeoQuery on MLU590

[GeoQuery](https://github.com/Xiaoc7/GeoQuery) refines novel views of a 3D scene with a diffusion model. This example fits Gaussian splats to nine training photos of the Mip-NeRF 360 Kitchen scene and renders 35 held-out views at 779 × 520.

## Inference

```sh
bash tianyi/platforms/MLU_590/geoquery/run.sh --output /outputs/geoquery
```

The script downloads [Kitchen](https://jonbarron.info/mipnerf360/), [Depth Anything 3](https://huggingface.co/depth-anything/DA3METRIC-LARGE), [GeoQuery](https://huggingface.co/DIG-UESTC/GeoQuery) and [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo). Only the nine training views supply depth and image features. After 3,000 steps, find the refined images in `outputs/geoquery/renders/novel/2999/Fixed`.

## Evaluation

```sh
python3 evaluation/geoquery/evaluate_MLU590.py --model geoquery
```

This command runs the full scene fit and scores the raw and refined views. It writes `metrics_35.csv` and `aggregate_metrics.json` under `outputs/geoquery-mlu590`. Mean refined PSNR was **17.2004 dB** on MLU590 and **17.6899 dB** on A100.
