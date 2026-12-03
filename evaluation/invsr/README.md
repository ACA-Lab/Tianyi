# InvSR portrait super-resolution

```sh
python3 evaluation/invsr/evaluate.py --model invsr
```

Each of the 96 Commons 2025 face crops is resized from 512 × 512 to a 256 × 256 target and then to a 64 × 64 input with Pillow bicubic interpolation. Both noise predictors use seeds 42–137 in crop order. The evaluator writes the restored PNGs, per-image RGB MSE and PSNR, and the arithmetic mean of the 96 PSNR values for each checkpoint. All target pixels contribute to the score. [Sources and attribution](../commons_portraits/README.md)
