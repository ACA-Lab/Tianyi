# Pixel Art XL on MetaX C500

[Pixel Art XL](https://huggingface.co/nerijs/pixel-art-xl) is a LoRA for generating pixel art with [SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0). The first run downloads the base model from ModelScope and the adapter from Hugging Face.

## Inference

[Build the shared C500 image and select a card](../README.md#setup). Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/pixel_art_xl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Both platforms use FP16 weights, LoRA scale 1, 512 × 512 images, 50 Euler steps, guidance 7.5 and a CPU generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts with seeds 42–141. The overall score averages single-object and two-object accuracy. Both platforms scored **0.125**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixel_art_xl
```
