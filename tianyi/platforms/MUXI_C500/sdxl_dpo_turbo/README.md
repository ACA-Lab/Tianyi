# SDXL DPO Turbo on MetaX C500

SDXL DPO Turbo is an SDXL text-to-image checkpoint tuned with preference optimization. Both platforms use the same FP16 weights, 512 × 512 images, 50 Euler steps with leading timestep spacing, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers checkpoint on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [SDXL DPO Turbo checkpoint](https://huggingface.co/thibaud/sdxl_dpo_turbo/tree/dc2cc23979a6bab82905ec6354fbd34aa82ad813)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_dpo_turbo/run.sh \
  --prompt 'a photo of a station clock at dusk' --seed 42 --output /outputs/clock.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.8125** on both platforms. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_dpo_turbo
```
