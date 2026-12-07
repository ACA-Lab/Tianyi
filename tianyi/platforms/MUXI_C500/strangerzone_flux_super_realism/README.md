# FLUX Super Realism on MetaX C500

Super Realism adds a photorealistic style to FLUX.1-dev. Both platforms use BF16 with model CPU offload, 512 × 512 images, 20 Flow Match Euler steps, guidance 3.5, a 256-token limit, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and LoRA on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Super Realism adapter](https://huggingface.co/strangerzonehf/Flux-Super-Realism-LoRA/tree/321693353a5c05fe013ad431578d97e866159515)

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_super_realism/run.sh \
  --prompt 'a street photograph of a cyclist after rain' --seed 42 --output /outputs/cyclist.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.925** on C500 and **0.9375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_super_realism
```
