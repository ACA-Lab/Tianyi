# Retro Pixel FLUX LoRA on MetaX C500

Retro Pixel adapts FLUX.1-dev to generate pixel-art images. C500 and A100 use the same BF16 base and load the unfused adapter at scale 1.0. Both use 512 × 512 output, 20 Flow Match Euler steps, guidance 3.5, a maximum text sequence length of 256, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base and adapter on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Retro Pixel adapter](https://huggingface.co/prithivMLmods/Retro-Pixel-Flux-LoRA/tree/fd15150d154c9cf2ab68ce30dca7ee6c05729578)

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_retro_pixel/run.sh \
  --prompt 'pixel art of a village at dusk with lanterns' --seed 42 --output /outputs/village.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.91875** on C500 and **0.89375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_retro_pixel
```
