# GeoQuery

Use a prepared Mip-NeRF 360 COLMAP scene and its reference depth maps to fit a Gaussian scene and refine its novel views. The archived run used one A100. [Checkpoint](https://huggingface.co/DIG-UESTC/GeoQuery/tree/78862f07c9711f6b384215073838a90be457365e) · [GeoQuery source](https://github.com/Xiaoc7/GeoQuery/tree/8439c4ffdf87783c9dbc29329c72df77ab13e01d)

```sh
bash tianyi/models/geoquery/run.sh --scene /outputs/kitchen_train_only --depth-root /outputs/depth --output /outputs/geoquery
```

The scene supplies factor-four images, COLMAP cameras and points, and `train_test_split_9.json`. Put the training depth arrays under `<depth-root>/mipnerf360/<scene>/9_views/depth/`.

[Kitchen evaluation](../../../evaluation/geoquery/README.md)
