# Retro Pixel for FLUX

Retro Pixel renders a scene as pixel art. The launcher prefixes the prompt
with `Retro Pixel,` and applies the LoRA at strength 1.0.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/prithivMLmods/Retro-Pixel-Flux-LoRA/tree/fd15150d154c9cf2ab68ce30dca7ee6c05729578)
from Hugging Face. It generates a 1024 × 1024 image in BF16 with 28 steps,
guidance 3.5 and a maximum text length of 512 tokens.

```bash
bash tianyi/models/prithiv_flux_retro_pixel/run.sh \
    --prompt 'a small harbor at dusk with lights on the pier' --seed 42 --output /outputs/prithiv_flux_retro_pixel.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141. The CPU generator supplies the initial noise for both platforms.

```bash
python3 evaluation/geneval/evaluate.py --model prithiv_flux_retro_pixel
```
