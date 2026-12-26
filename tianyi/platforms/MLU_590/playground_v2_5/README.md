# Playground v2.5 on MLU590

Playground v2.5 generates 1024 × 1024 images from text using an SDXL pipeline.
The text encoders, UNet and VAE run in FP16 on one MLU590. The pipeline uses
the native MLU generator with the same seeds as A100.

## Inference

Run from the repository root. The first run downloads the
[FP16 components](https://huggingface.co/playgroundai/playground-v2.5-1024px-aesthetic/tree/1e032f13f2fe6db2dc49947dbdbd196e753de573)
from Hugging Face. The [A100 configuration](../../../models/playground_v2_5/config.json)
keeps the default image size and EDM DPM-Solver multistep scheduler, with
50 steps and guidance 3.

```bash
bash tianyi/platforms/MLU_590/playground_v2_5/run.sh \
    --prompt 'a red canoe on a still lake at dawn' --seed 42 --output /outputs/playground_v2_5/canoe.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model playground_v2_5
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141.
The CPU scorer averages accuracy for the 80 single-object and 20 two-object
prompts with equal weight per group. MLU590 scored **0.80000** and A100 **0.80625**.
