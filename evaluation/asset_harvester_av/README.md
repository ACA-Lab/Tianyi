# Asset Harvester AV example

The archived run used two conditioning views from NVIDIA's example object `0d7b602f2da8c364`. It generated 16 views with 10 denoising steps, seed 42 and BF16 on one A100. The evaluation downloads the published object, renders the PLY at three held-out poses and aligns each render to the reference-mask bounding box using NVIDIA's benchmark utilities. [NVIDIA AV examples](https://github.com/NVIDIA/asset-harvester/tree/fc581868172b284ca50a1fa70825e73769791713/data_samples/rectified_AV_objects)

```bash
python3 evaluation/asset_harvester_av/evaluate.py
```

The archived full-image PSNR was **23.577480 dB**. Foreground-only PSNR was **16.331006 dB**. The background occupies much of each frame, and the three reference views come from a single object.

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/asset_harvester/README.md)
and run from the repository root. The evaluator downloads the same NVIDIA
object, generates 16 views with seed 42, BF16, 10 steps and guidance 2,
then renders the Gaussian PLY at the three held-out poses.

```sh
python3 -m evaluation.asset_harvester_av.evaluate_MUXIC500
```

Both platforms use the reference-mask bounding boxes for alignment with
rotation search disabled. The mean full-image PSNR for this one object was
**23.703760 dB** on C500 and **23.577480 dB** on A100. Per-view scores and
foreground PSNR are in `outputs/asset_harvester_av_muxic500/metrics.json`.
