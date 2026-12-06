# HighRiseMixV2 (M000001)

HighRiseMixV2 is a Stable Diffusion checkpoint for text-to-image generation. The [pinned checkpoint and CLIP files](../../../models/highrise_mix/config.json) run in FP16 on MLU590 at 512 × 512 with 20 DDIM steps, guidance 7.5 and an MLU generator.

## Inference

Run from the repository root. The first run downloads the checkpoint and CLIP files to the shared cache.

```bash
bash tianyi/platforms/MLU_590/highrise_mix/run.sh --prompt 'a photo of a bench' --output /outputs/highrise_mix.png
```

## Evaluation

GenEval generates 100 images on the MLU and scores them on the CPU in the same image. The archived MLU590 retest scored **0.68125**, matching the A100 reference.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model highrise_mix
```
