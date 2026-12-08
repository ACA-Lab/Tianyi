# TerDiT 600M on MetaX C500

TerDiT generates a 256 × 256 image from an ImageNet class label. It uses the author's ternary EMA checkpoint, 50 denoising steps, guidance 4 and the EMA VAE. Both platforms use FP32 with TF32 enabled. The launcher downloads the [TerDiT weights](https://huggingface.co/lucky-lance/TerDiT/tree/95795f0e2af93e93b8759b78dabd815d4a55efe3/600M_1750000) and [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/terdit_600m/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/terdit_600m
```

The [ImageNet evaluation](../../../../evaluation/imagenet_class_fid/README.md) generates one image for each of 100 classes and measures Clean-FID and KID against the same 100 class-matched validation photographs.

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_MUXIC500 --model terdit_600m
```
