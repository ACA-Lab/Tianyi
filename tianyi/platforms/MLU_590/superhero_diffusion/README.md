# Superhero Diffusion on MLU590

Superhero Diffusion is an SD 1.5 model for comic illustrations. The UNet,
VAE and CLIP text encoder run in FP16 on one MLU590. The adapter advances
the MLU generator and approximates the initial CUDA noise with Philox.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/ogkalu/Superhero-Diffusion/tree/0227306152965e9af9f855cae95bdfb30dc1cbe8),
[SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/v1-inference.yaml)
and [CLIP files](https://huggingface.co/unsloth/FLUX.1-schnell/tree/9df3faa7ae3b6ddf0b2b69bb78616372897cc65c)
from Hugging Face. The [A100 configuration](../../../models/superhero_diffusion/config.json)
uses 512 × 512, guidance 7.5 and 20 PNDM steps. The scheduler calls the UNet
21 times because it repeats a timestep at startup.

```bash
bash tianyi/platforms/MLU_590/superhero_diffusion/run.sh \
    --prompt 'a comic book illustration of a city skyline at sunset' --seed 42 --output /outputs/superhero_diffusion/city.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model superhero_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141.
The CPU scorer accepted 79/80 single-object and 4/20 two-object images on MLU590.
Both platforms scored **0.59375**.
