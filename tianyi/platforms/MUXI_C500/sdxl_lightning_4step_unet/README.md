# SDXL-Lightning four-step UNet on MetaX C500

SDXL-Lightning is a distilled SDXL denoiser for generating images in a small number of steps. C500 and A100 load the same four-step UNet and SDXL base weights in FP16. The acceptance settings use 768 × 768 output, four Euler steps with trailing timesteps, guidance 0, and a seeded GPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads both pinned checkpoints on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Lightning UNet](https://huggingface.co/ByteDance/SDXL-Lightning/tree/c9a24f48e1c025556787b0c58dd67a091ece2e44) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_lightning_4step_unet/run.sh \
  --prompt 'a red fox beside a mountain lake at sunrise' --seed 42 --output /outputs/fox.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.73125** on C500 and **0.76250** on A100. Rescoring both image sets with the shared CPU scorer reproduced all 200 correctness labels. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_lightning_4step_unet
```
