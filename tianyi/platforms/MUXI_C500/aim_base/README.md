# AiM Base on MetaX C500

[AiM](https://github.com/hp-l33/AiM/tree/ea0ca619b030936478d1c9474a4b5b70a590804a)
draws an ImageNet class and samples 256 image tokens with Mamba2.
The [Base checkpoint](https://huggingface.co/hp-l33/aim-base/tree/8ffc6838da82ea7c307166f2656730a6a4a62dfa)
decodes them into a 256 × 256 image. The A100 sampler uses temperature 1,
top-k 600, top-p 0.98 and guidance 5 on both platforms.

## Inference

Export the FP32 exponential and reciprocal square root rounding tables
once on an A100. The tables depend only on the arithmetic and can be
reused across AiM checkpoints.

```sh
bash scripts/run_a100.sh a100-cu124-py310 python -m tianyi.platforms.MUXI_C500.aim_base.capture
```

Copy `outputs/aim-exp.npy` and `outputs/aim-rsqrt.npy` to `outputs/` on the
C500 host. Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Mamba2 runs
in FP32 on C500. The decoder uses the host CPU with AVX2 to reproduce
the TF32 convolution reductions and FP32 normalization.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/aim_base/run.sh --seed 42 --output-dir /outputs/aim_base
```

## Evaluation

Place the [ImageNetV2 reference features](../../../../evaluation/imagenetv2_kid/README.md)
in `$TIANYI_ASSET_DIR`. On 100 samples from seeds 42–141, Clean-FID
measured KID 0.02810222 on C500 and 0.02777827 on A100.

```sh
python3 -m evaluation.imagenetv2_kid.evaluate_MUXIC500 --model aim_base
```
