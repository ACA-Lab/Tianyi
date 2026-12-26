# GeoQuery on MetaX C500

GeoQuery fits a Gaussian scene to posed images and depth estimates, then
refines rendered views. C500 uses the same [GeoQuery checkpoint](https://huggingface.co/DIG-UESTC/GeoQuery/tree/78862f07c9711f6b384215073838a90be457365e)
and 3,000 optimization steps as A100. The rendering and SoftSplat extensions
are built for MetaX in the shared image.

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to the allocated card, and put the prepared scene
and training depth arrays in `outputs/`. The scene layout is described in
the [GeoQuery inference guide](../../../models/geoquery/README.md).

```bash
tianyi/platforms/MUXI_C500/geoquery/run.sh --scene /outputs/kitchen_train_only \
  --depth-root /outputs/depth --output /outputs/geoquery
```

## Evaluation

The [Kitchen evaluation](../../../../evaluation/geoquery/README.md)
downloads Mip-NeRF 360 and reconstructs depth from the same nine training
images. It scores 35 held-out views.

The evaluator writes per-view and aggregate scores to `outputs/geoquery-muxic500/`.

```sh
python3 -m evaluation.geoquery.evaluate_MUXIC500
```
