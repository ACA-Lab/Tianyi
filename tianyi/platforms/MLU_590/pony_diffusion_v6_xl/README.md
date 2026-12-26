# Pony Diffusion V6 XL on MLU590

Pony Diffusion V6 XL is an SDXL model for character illustrations. The text encoders
and UNet use FP16, and the VAE decodes in FP32.
On MLU590 both CLIP encoders process the 77 attention keys in blocks of 64 and
13. The UNet adds the bias after rounding each convolution result to FP16.

## Inference

Run from the repository root. The first run downloads the
[Diffusers components](https://huggingface.co/stablediffusionapi/Pony-Diffusion-V6-XL/tree/e4aa34ab663e915113703e0e3ea365a14f0d0e46)
from Hugging Face. The [A100 configuration](../../../models/pony_diffusion_v6_xl/config.json)
uses 50 Euler steps at 512 × 512, guidance 7.5, an empty negative prompt and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/pony_diffusion_v6_xl/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/pony_diffusion_v6_xl/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pony_diffusion_v6_xl
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator averages the accuracies for 80 single-object and 20 two-object
prompts. Mean accuracy was **0.50000** on MLU590 and **0.49375** on A100.
