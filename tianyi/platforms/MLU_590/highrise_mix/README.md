# HighRiseMixV2 (M000001)

HighRiseMixV2 is a Stable Diffusion checkpoint for text-to-image generation. The [pinned checkpoint and CLIP files](../../../models/highrise_mix/config.json) run in FP16 on MLU590 at 512 × 768 with DPM++ 2M Karras, 25 steps, guidance 9 and CPU seeds.

## Inference

Run from the repository root. The first run downloads the checkpoint and CLIP files to the shared cache.

```bash
bash tianyi/platforms/MLU_590/highrise_mix/run.sh --prompt 'a photo of a bench' --output /outputs/highrise_mix.png
```

## Evaluation

GenEval generates 100 images on the MLU and scores them on the CPU in the same image. The MLU590 and A100 retests both scored **0.75625** with these settings.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model highrise_mix
```
