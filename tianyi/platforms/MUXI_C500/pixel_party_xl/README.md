# Pixel Party XL on MetaX C500

Pixel Party XL is a text-to-image model that pairs a fine-tuned UNet with
the SDXL base text encoders, tokenizers and VAE. Both platforms use
512 × 512 images, 50 Euler steps, guidance 7.5, an empty negative prompt
and a CPU seed. The denoiser and text encoders run in FP16.
[Pixel Party XL weights](https://huggingface.co/pixelparty/pixel-party-xl/tree/e9ff227b23ee60761aa253a42d949e1737606077) ·
[SDXL base components](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

Run from the repository root with the shared C500 image. The first run
downloads the pinned components.

```sh
bash tianyi/platforms/MUXI_C500/pixel_party_xl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/pixel-party.png
```

The evaluator uses the same 100 GenEval prompts and seeds as A100. Mean
category accuracy was 0.13750 on A100 and 0.13125 on C500.
[GenEval dataset and setup](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixel_party_xl
```
