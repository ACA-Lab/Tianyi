# FLUX How2Draw (M000720)

The [pinned LoRA](../../../models/glif_how2draw/config.json) is fused into FLUX.1-dev before moving to MLU. The archived run used 1024 × 1024, 28 steps and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/glif_how2draw/run.sh --prompt 'a photo of a bench' --output /outputs/how2draw.png
python3 evaluation/geneval/evaluate_MLU590.py --model glif_how2draw
```

Archived MLU590 GenEval100 score **0.95625**.
