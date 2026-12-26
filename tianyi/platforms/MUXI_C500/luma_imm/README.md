# Luma IMM on MetaX C500

Luma IMM generates a 256 × 256 image from an ImageNet class label. It uses the same eight-step uniform pushforward sampler, identity time embedding and guidance 1.5 as A100. The launcher fetches the [IMM checkpoint](https://huggingface.co/lumaai/imm/tree/b752647dc2678a1f6bcb3a14ad5009b6e19f3b9a) and [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/luma_imm/run.sh \
  --class-id 6 --seed 42 --output /outputs/imm.png
```

The [ImageNetV2 evaluation](../../../../evaluation/imm_imagenetv2/README.md) generates 100 images in batches of four and reports KID and FID against the matched-frequency test split.

```sh
python3 -m evaluation.imm_imagenetv2.evaluate_MUXIC500
```
