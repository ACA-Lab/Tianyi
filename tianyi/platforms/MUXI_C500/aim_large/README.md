# AiM Large on MetaX C500

[AiM Large](https://huggingface.co/hp-l33/aim-large/tree/a7ca919feee156638373a26de03e2207cec8a871)
uses Mamba2 to sample 256 tokens for a 256 × 256 ImageNet image.
The shared A100 loop draws a class and samples with temperature 1,
top-p 0.98, top-k 600 and guidance 5. The C500 sampler uses the
Philox offset after the class draw to reproduce the A100 token draws.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500)
and place the [AiM rounding tables](../aim_base/README.md) in `outputs/`.
Set `MUXI_RENDER_DEVICE` to the assigned render node. Mamba2 runs in FP32
on C500 and the decoder uses the host CPU with AVX2.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/aim_large/run.sh --seed 42 --output-dir /outputs/aim_large
```

## Evaluation

Place the [ImageNetV2 reference features](../../../../evaluation/imagenetv2_kid/README.md)
beside the tables. For seeds 42–141, Clean-FID measured KID 0.01747559
on C500 and 0.01791565 on A100.

```sh
python3 -m evaluation.imagenetv2_kid.evaluate_MUXIC500 --model aim_large
```
