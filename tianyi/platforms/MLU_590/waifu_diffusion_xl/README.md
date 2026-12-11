# Waifu Diffusion XL Aesthetic 0.9 on MLU590

[WDXL Aesthetic 0.9](https://huggingface.co/hakurei/waifu-diffusion-xl/tree/2f87f9766e60315243f4594f331dfa208cba8485) is an SDXL checkpoint for anime-style illustrations. The launcher shares A100's loader, which fetches the pinned [converted UNet](https://huggingface.co/Birchlabs/waifu-diffusion-xl-unofficial/tree/e3e9ec8d0609b2f8f4e340644454ab95fe2a9fe8) and [SDXL text encoders and VAE](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b).

## Inference

```sh
bash tianyi/platforms/MLU_590/waifu_diffusion_xl/run.sh --prompt 'an anime illustration of a bench at dusk' --seed 42 --output /outputs/waifu_diffusion_xl/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model waifu_diffusion_xl
```

Both platforms use FP16 weights, 512 × 512 output, 50 Euler steps, guidance 7.5 and a CPU noise generator. The archived GenEval scores over 100 prompts were 0.55000 on MLU590 and 0.56875 on A100.
