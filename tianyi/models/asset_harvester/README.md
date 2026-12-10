# Asset Harvester

Asset Harvester generates 16 views from calibrated object crops and lifts them to a Gaussian PLY with TokenGS. The A100 launcher uses one GPU at BF16 and downloads the published checkpoints. The input folder follows NVIDIA's `sample_paths.json` and `input_views/` layout. [Model](https://huggingface.co/nvidia/asset-harvester) · [Upstream input format](https://github.com/NVIDIA/asset-harvester/tree/fc581868172b284ca50a1fa70825e73769791713)

Example input · [av-example](av-example/)

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs" bash tianyi/models/asset_harvester/run.sh \
    --data-root /workspace/tianyi/models/asset_harvester/av-example --output-dir /outputs/asset_harvester
```

[AV example evaluation](../../../evaluation/asset_harvester_av/README.md)
