# Pixel Art XL on MetaX C500

[Pixel Art XL](https://huggingface.co/nerijs/pixel-art-xl) is a LoRA for
pixel art. The pinned [SDXL Base 1.0 release](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)
includes the 0.9 VAE recommended by the author.

## Inference

Follow the [C500 setup](../README.md#setup). The runner downloads both
checkpoints from Hugging Face. It generates a 1024 × 1024 image with LoRA
strength 1, 50 Euler steps and guidance 7.5.

```sh
bash tianyi/platforms/MUXI_C500/pixel_art_xl/run.sh \
  --prompt 'a red bicycle' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#pixel-art-xl-on-metax-c500)
scores the first 100 prompts at full resolution with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixel_art_xl
```
