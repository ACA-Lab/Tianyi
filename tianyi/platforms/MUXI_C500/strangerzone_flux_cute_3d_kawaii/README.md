# FLUX Cute 3D Kawaii on MetaX C500

Cute 3D Kawaii adds a toy-like 3D illustration style to FLUX.1-dev. Both platforms use BF16 with model CPU offload, 512 × 512 images, 20 Flow Match Euler steps, guidance 3.5, a 256-token limit, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and LoRA on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Cute 3D Kawaii adapter](https://huggingface.co/strangerzonehf/Flux-Cute-3D-Kawaii-LoRA/tree/a07768e1de75fc2ef819b7230372bb32665087d9)

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_cute_3d_kawaii/run.sh \
  --prompt 'a tiny toy astronaut watering a flower' --seed 42 --output /outputs/astronaut.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.91875** on C500 and **0.89375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_cute_3d_kawaii
```
