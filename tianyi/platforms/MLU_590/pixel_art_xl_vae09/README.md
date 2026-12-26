# Pixel Art XL with the SDXL 0.9 VAE on MLU590

[Pixel Art XL](https://huggingface.co/nerijs/pixel-art-xl/tree/8bf4a4d9ea283e00a51fafda8e0539f8248ea037) is a text-to-image LoRA for pixel art. The [pinned SDXL Base 1.0 release](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) supplies the 0.9 VAE recommended by the author.

## Inference

The first run downloads the base model and LoRA from Hugging Face. The runner uses LoRA strength 1, 50 Euler steps and guidance 7.5. It writes a 1024 × 1024 PNG.

```sh
bash tianyi/platforms/MLU_590/pixel_art_xl_vae09/run.sh --prompt 'a red bicycle' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pixel_art_xl_vae09
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141. The scorer reads the full-resolution images. GenEval recognized the requested objects in 67/80 single-object images and 10/20 two-object images. The mean across the two categories was **0.66875**.
