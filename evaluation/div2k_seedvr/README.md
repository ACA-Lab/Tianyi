# DIV2K 4× reconstruction on 64-pixel crops

```sh
python3 evaluation/div2k_seedvr/evaluate.py --model seedvr2_3b
```

Each of the 100 DIV2K validation images contributes a 16 × 16 crop from the official bicubic LR image and an aligned 64 × 64 HR reference. In file order 0801–0900, Python's `random.Random(42 + position)` draws the horizontal and then vertical LR coordinate uniformly from the valid crop origins. The model uses the same seed for that crop. [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

The evaluator writes PNGs and reports per-image and mean RGB PSNR and SSIM across all 64 × 64 pixels. SSIM uses a 7 × 7 uniform window and sample covariance.

## MetaX C500

[SeedVR2 3B on C500](../../tianyi/platforms/MUXI_C500/seedvr2_3b/README.md) uses the same crop coordinates and per-image seeds as A100. The evaluator downloads the official validation archives, restores each crop independently on one card and scores all 100 pairs on the CPU.

```sh
python3 -m evaluation.div2k_seedvr.evaluate_MUXIC500 --model seedvr2_3b
```

The reference and restored PNGs, per-image `patches.jsonl` and summary `metrics.json` are saved under `outputs/seedvr2_3b/div2k_seedvr_muxic500/`.
