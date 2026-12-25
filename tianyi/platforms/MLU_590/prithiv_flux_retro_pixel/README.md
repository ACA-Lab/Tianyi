# Retro Pixel for FLUX on MLU590

Retro Pixel renders a scene as pixel art. The launcher prefixes the prompt
with `Retro Pixel,` and applies the LoRA at strength 1.0.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/prithivMLmods/Retro-Pixel-Flux-LoRA/tree/fd15150d154c9cf2ab68ce30dca7ee6c05729578)
from Hugging Face. Inference uses BF16 at 1024 × 1024 with 28 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/prithiv_flux_retro_pixel/run.sh \
    --prompt 'a small harbor at dusk with lights on the pier' --seed 42 --output /outputs/prithiv_flux_retro_pixel.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_retro_pixel
```
