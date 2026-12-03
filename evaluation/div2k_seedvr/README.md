# DIV2K 4× reconstruction on 64-pixel crops

```sh
python3 evaluation/div2k_seedvr/evaluate.py --model seedvr2_3b
```

Each of the 100 DIV2K validation images contributes a 16 × 16 crop from the official bicubic LR image and an aligned 64 × 64 HR reference. In file order 0801–0900, Python's `random.Random(42 + position)` draws the horizontal and then vertical LR coordinate uniformly from the valid crop origins. The model uses the same seed for that crop. [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

The evaluator writes PNGs and reports per-image and mean RGB PSNR and SSIM across all 64 × 64 pixels. SSIM uses a 7 × 7 uniform window and sample covariance.
