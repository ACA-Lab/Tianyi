# Asset Harvester AV example

The archived run used two conditioning views from NVIDIA's example object `0d7b602f2da8c364`. It generated 16 views with 10 denoising steps, seed 42 and BF16 on one A100. The evaluation downloads the published object, renders the PLY at three held-out poses and aligns each render to the reference-mask bounding box using NVIDIA's benchmark utilities. [NVIDIA AV examples](https://github.com/NVIDIA/asset-harvester/tree/fc581868172b284ca50a1fa70825e73769791713/data_samples/rectified_AV_objects)

```bash
python3 evaluation/asset_harvester_av/evaluate.py
```

The archived full-image PSNR was **23.577480 dB**. Foreground-only PSNR was **16.331006 dB**. The background occupies much of each frame, and the three reference views come from a single object.
