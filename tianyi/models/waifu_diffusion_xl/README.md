# Waifu Diffusion XL Aesthetic 0.9

Generate an image on one A100.

```sh
bash tianyi/models/waifu_diffusion_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/waifu_diffusion_xl/bench.png
```

The archived run used the WDXL Aesthetic 0.9 UNet with the SDXL 1.0 text encoders and VAE. The four component weight files match the archived checkpoint hashes. Sampling used FP16, 512 × 512 images, 50 Euler steps, guidance 7.5 and a CPU random generator. [Author checkpoint](https://huggingface.co/hakurei/waifu-diffusion-xl/tree/2f87f9766e60315243f4594f331dfa208cba8485) · [Converted UNet](https://huggingface.co/Birchlabs/waifu-diffusion-xl-unofficial/tree/e3e9ec8d0609b2f8f4e340644454ab95fe2a9fe8) · [SDXL components](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [Sampling parameters](config.json)

Run the full 100-prompt evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model waifu_diffusion_xl
```

The archived detector marked 67/80 single-object and 6/20 two-object images correct. The mean category accuracy is **0.56875**. [GenEval protocol](../../../evaluation/geneval/README.md)
