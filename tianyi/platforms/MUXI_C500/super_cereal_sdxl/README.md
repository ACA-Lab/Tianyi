# Super Cereal SDXL on MetaX C500

Super Cereal SDXL applies a LoRA to SDXL Base 1.0 for cereal-box illustrations. C500 and A100 use the same FP16 base and unfused adapter at scale 1.0. Both generate 512 × 512 images with 50 Euler steps, guidance 7.5, and a seeded CPU generator. The negative prompt is left unset on both platforms.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned SDXL base and LoRA on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [SDXL Base 1.0 weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [Super Cereal SDXL adapter](https://huggingface.co/ostris/super-cereal-sdxl-lora/tree/89e228d4c5aec115d3db467640570558a94f0b48)

```sh
bash tianyi/platforms/MUXI_C500/super_cereal_sdxl/run.sh \
  --prompt 'a vintage cereal box featuring a red panda' --seed 42 --output /outputs/cereal-box.png
```

## Evaluation

The 100-prompt GenEval retest using the shared settings scored **0.80000** on C500 and **0.79375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model super_cereal_sdxl
```
