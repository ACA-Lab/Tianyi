# Rae Diffusion XL v2 on MLU590

Rae Diffusion XL v2 is an SDXL text-to-image model. The two text encoders,
UNet and VAE load in FP16. On MLU590, GroupNorm rounds the mean and reciprocal
standard deviation to FP16 before applying the scale and bias in FP32.

## Inference

Run from the repository root. The first run downloads the
[SDXL components](https://huggingface.co/Raelina/Rae-Diffusion-XL-V2/tree/98624df9b2a3ee51d19e52bec61bdccd93339995)
from Hugging Face. The [A100 configuration](../../../models/rae_diffusion_xl_v2/config.json)
sets the image size to 512 × 512, with 50 Euler steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/rae_diffusion_xl_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/rae_diffusion_xl_v2/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model rae_diffusion_xl_v2
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds
42–141. The CPU evaluator averages the accuracies for 80 single-object and
20 two-object prompts. MLU590 scored **0.50625** and A100 scored **0.4875**.
