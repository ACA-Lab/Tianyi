# ARPG ImageNetV2 evaluation on MetaX C500

Generate ten images per ImageNet class with seed `42 + position`, then
compare the outputs with the 10,000 matched-frequency images from
[ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2).
FID and KID use the same PyTorch FID InceptionV3 pool3 features as the
A100 evaluation. KID uses 100 subsets of 1,000 images with seed 42.

Set `MUXI_RENDER_DEVICE` for a single card or `MUXI_RENDER_DEVICES` to a
comma-separated list of cards. The evaluator divides generation across the
allocated cards and scores the images on CPU.

```sh
python3 -m evaluation.arpg_imagenetv2.evaluate_MUXIC500
```

Use `--score-only` to score an existing output directory. The 10,000
archived C500 outputs scored **29.981042 FID** and **0.01753919 KID**
with the A100 image order.
[Inference setup](../../tianyi/platforms/MUXI_C500/arpg/README.md)
