# FLUX Midjourney Mix on MetaX C500

Midjourney Mix is a FLUX.1-dev LoRA for stylized illustrations. Both platforms use BF16 with model CPU offload, 512 × 512 images, 20 Flow Match Euler steps, guidance 3.5, a 256-token limit, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base model and LoRA on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [Midjourney Mix adapter](https://huggingface.co/strangerzonehf/Flux-Midjourney-Mix-LoRA/tree/7403da5790dc799ac5343faf74b26d25dafc4c88)

```sh
bash tianyi/platforms/MUXI_C500/strangerzone_flux_midjourney_mix/run.sh \
  --prompt 'a glass observatory above a valley of clouds' --seed 42 --output /outputs/observatory.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.84375** on C500 and **0.875** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model strangerzone_flux_midjourney_mix
```
