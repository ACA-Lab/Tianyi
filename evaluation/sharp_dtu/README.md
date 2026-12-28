# SHARP on DTU scan 103

The evaluation takes view 15 from the
[public DTU data](https://huggingface.co/datasets/saic3d/dtu_training/tree/333e084ff4deeedaf0638a2c7ba4519ba349610c),
fits scale with its source depth and renders held-out view 23. It measures
sRGB PSNR only where the target render has alpha above 0.1. In the paired
evaluation, C500 scored 14.8523 dB and A100 scored 14.8514 dB.

With the [C500 inference environment](../../tianyi/platforms/MUXI_C500/sharp_coreml_cuda/README.md)
ready, run

```sh
python3 -m evaluation.sharp_dtu.evaluate_MUXIC500
```

For A100, run `python3 -m evaluation.sharp_dtu.evaluate` with the SHARP A100 image.

On [Ascend 910B](../../tianyi/platforms/Ascend_910B/sharp_coreml_cuda/), run
`python3 -m evaluation.sharp_dtu.evaluate_ascend910b`. CPU rendering of the
predicted scene gave 14.8515 dB.
