# FLUX Animex v2 on MetaX C500

Animex v2 adds an anime illustration style to FLUX.1-dev. Both platforms use BF16 with model CPU offload, 512 × 512 images, 20 Flow Match Euler steps, guidance 3.5, and a 256-token limit. C500 uses the same seed and GPU generator arguments as A100 and reproduces the initial noise used in C500 acceptance.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and LoRA on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Animex v2 adapter](https://huggingface.co/strangerzonehf/Flux-Animex-v2-LoRA/tree/a6efff529976ed297d5d81d4c8018c947cd9b637)

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_animex_v2/run.sh \
  --prompt 'an anime illustration of a seaside train station' --seed 42 --output /outputs/station.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.94375** on C500 and **0.91875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_animex_v2
```
