# FLUX Ton618 Epic Realism on MetaX C500

Ton618 Epic Realism is a FLUX.1-dev LoRA for photorealistic images. Both platforms keep the adapter unfused at scale 1.0, run inference in FP16, and decode with the VAE in FP32. Sampling uses 1024 × 1024 images, 28 Flow Match Euler steps, guidance 3.5, a 512-token limit, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and adapter on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Ton618 Epic Realism adapter](https://huggingface.co/prithivMLmods/Ton618-Epic-Realism-Flux-LoRA/tree/1c5cf898d8d1b1b76c58e80fa38f5947e79838a3)

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_ton618_epic_realism/run.sh \
  --prompt 'a street photograph of a busy market at dusk' --seed 42 --output /outputs/market.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.875** on both platforms. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_ton618_epic_realism
```
