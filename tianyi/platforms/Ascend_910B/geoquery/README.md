# GeoQuery on Ascend 910B

Fit a scene from [nine training views and their depth maps](../../../models/geoquery/), then refine its novel views with [GeoQuery](https://huggingface.co/DIG-UESTC/GeoQuery) and [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo).

```bash
bash tianyi/platforms/Ascend_910B/geoquery/run.sh --scene /outputs/kitchen_train_only --depth-root /outputs/depth --output /outputs/geoquery
```

The [Kitchen evaluation](../../../../evaluation/geoquery/) downloads [Mip-NeRF 360](https://jonbarron.info/mipnerf360/), estimates training depths with [DA3](https://huggingface.co/depth-anything/DA3METRIC-LARGE) and scores 35 held-out views.

```bash
python3 -m evaluation.geoquery.evaluate_ascend910b
```
