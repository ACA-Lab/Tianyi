# Pixel Party XL on MLU590

Pixel Party XL pairs a custom UNet with the text encoders and VAE from SDXL Base.
On MLU590, GroupNorm rounds the mean and reciprocal standard deviation to FP16
before applying the scale and bias in FP32.

## Inference

Run from the repository root. The first run downloads the
[Pixel Party UNet](https://huggingface.co/pixelparty/pixel-party-xl/tree/e9ff227b23ee60761aa253a42d949e1737606077)
and [SDXL Base components](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)
from Hugging Face. The [A100 configuration](../../../models/pixel_party_xl/config.json)
uses 50 Euler steps at 512 × 512, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/pixel_party_xl/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/pixel_party_xl/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pixel_party_xl
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator averages the accuracies for 80 single-object and 20 two-object
prompts. MLU590 scored **0.13125** and A100 scored **0.1375**.
