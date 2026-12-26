# Asset Harvester on MLU590

Asset Harvester generates 16 views from calibrated object crops and lifts them into a Gaussian PLY with TokenGS. The launcher downloads the published weights and runs diffusion and lifting in BF16. Input scenes use NVIDIA's `sample_paths.json` and `input_views/` layout. [Model](https://huggingface.co/nvidia/asset-harvester) · [Input format](https://github.com/NVIDIA/asset-harvester/tree/fc581868172b284ca50a1fa70825e73769791713)

Example input · [av-example](../../../models/asset_harvester/av-example/)

```bash
bash tianyi/platforms/MLU_590/asset_harvester/run.sh \
  --data-root /workspace/tianyi/models/asset_harvester/av-example \
  --output-dir /outputs/asset_harvester
```

```bash
python3 evaluation/asset_harvester_av/evaluate_MLU590.py --model asset_harvester
```

The evaluation uses NVIDIA's AV example with two input images, 10 denoising steps and seed 42. It renders three held-out camera views at 512×512 and computes full-image PSNR after mask alignment. The score and view comparisons are saved under `outputs/asset_harvester_av/`.
