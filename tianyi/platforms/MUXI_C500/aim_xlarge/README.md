# AiM XL on MetaX C500

[AiM XL](https://huggingface.co/hp-l33/aim-xlarge/tree/8cbec584337862e0f27150bac3255a6bf059eb4e)
uses 48 Mamba2 layers to generate 256 image tokens from an ImageNet
class. The VQ decoder produces a 256 × 256 image. The A100 sampling
loop draws the class and tokens from the same seed, with temperature 1,
top-p 0.98, top-k 600 and guidance 5.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and the [AiM rounding tables](../aim_base/README.md). Set
`MUXI_RENDER_DEVICE` to the assigned render node. XL uses FP32 weights,
a depthwise convolution for the class token and a recurrent update for
each image token. The decoder shares AiM Base’s AVX2 kernels.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/aim_xlarge/run.sh --seed 42 --output-dir /outputs/aim_xlarge
```

## Evaluation

Place the [ImageNetV2 reference features](../../../../evaluation/imagenetv2_kid/README.md)
beside the rounding tables. Clean-FID measured KID 0.01199788 on C500
and 0.01215560 on A100 over seeds 42–141.

```sh
python3 -m evaluation.imagenetv2_kid.evaluate_MUXIC500 --model aim_xlarge
```
