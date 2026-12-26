# Waifu Diffusion 1.5 Beta 3 on MetaX C500

Waifu Diffusion 1.5 Beta 3 is a Stable Diffusion model for anime-style images. The C500 and A100 acceptance runs use FP16, 512 × 512 output, 50 DPM-Solver++ steps, guidance 7.5, an empty negative prompt, and a seeded CPU generator. On C500, the CLIP text encoder runs a single prompt as two identical token rows and returns the first result.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Model weights](https://huggingface.co/waifu-diffusion/wd-1-5-beta3/tree/9c7a5d539bb3e89481d9a6303bdb56cad535f37f)

```sh
bash tianyi/platforms/MUXI_C500/wd_1_5_beta3/run.sh \
  --prompt 'anime illustration of a cat beside a lantern' --seed 42 --output /outputs/cat.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.66875** on C500 and A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model wd_1_5_beta3
```
