# Pixel Party XL

Generate an image on one A100.

```sh
bash tianyi/models/pixel_party_xl/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/pixel_party_xl/bench.png
```

The model supplies a custom UNet. The archived SDXL pipeline used its weights and configuration with the base model's text encoders, tokenizers and VAE. It generated 512 × 512 images in FP16 with 50 Euler steps, guidance 7.5 and a CPU random generator. [Pixel Party XL](https://huggingface.co/pixelparty/pixel-party-xl/tree/e9ff227b23ee60761aa253a42d949e1737606077) · [SDXL base components](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [Sampling parameters](config.json)

Run the 100-prompt GenEval evaluation.

```sh
python3 evaluation/geneval/evaluate.py --model pixel_party_xl
```

The archived detector marked 18/80 single-object and 1/20 two-object images correct. The mean category accuracy is **0.1375**. [GenEval protocol](../../../evaluation/geneval/README.md)
