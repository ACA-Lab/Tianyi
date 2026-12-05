# HighRiseMixV2 (M000001)

The [pinned checkpoint and CLIP files](../../../models/highrise_mix/config.json) run in FP16 at 512 × 512 with 20 DDIM steps, guidance 7.5 and an MLU generator.

```bash
bash tianyi/platforms/MLU_590/highrise_mix/run.sh --prompt 'a photo of a bench' --output /outputs/highrise_mix.png
python3 evaluation/geneval/evaluate_MLU590.py --model highrise_mix
```

Archived MLU590 GenEval100 score **0.68125**.
