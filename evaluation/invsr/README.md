# InvSR portrait super-resolution

On A100, run both noise predictors with the same 96 portraits.

```sh
python3 evaluation/invsr/evaluate.py --model invsr
```

On Ascend 910B, run both variants on one NPU.

```sh
python3 -m evaluation.invsr.evaluate_ascend910b --model invsr
```

On MetaX C500, follow the [InvSR setup](../../tianyi/platforms/MUXI_C500/invsr/README.md#inference) and run the shared scorer.

```sh
python3 evaluation/invsr/evaluate_MUXIC500.py --model invsr
```

The C500 run writes `metrics.json` and the `v5/` and `diftune/` results to `outputs/invsr/muxic500/`. Use `--output-dir` to change the destination.

Each of the 96 Commons 2025 face crops is resized from 512 × 512 to a 256 × 256 target and then to a 64 × 64 input with Pillow bicubic interpolation. Both noise predictors use seeds 42–137 in crop order. The evaluator writes the restored PNGs, per-image RGB MSE and PSNR, and the arithmetic mean of the 96 PSNR values for each checkpoint. All target pixels contribute to the score. [Sources and attribution](../commons_portraits/README.md)
