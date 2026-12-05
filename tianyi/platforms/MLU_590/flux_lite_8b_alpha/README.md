# FLUX.1 Lite 8B Alpha (M000697)

The [pinned checkpoint](../../../models/flux_lite_8b_alpha/config.json) runs on one MLU590 at 1024 × 1024 with 28 steps and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/flux_lite_8b_alpha/run.sh --prompt 'a photo of a bench' --output /outputs/flux_lite.png
python3 evaluation/geneval/evaluate_MLU590.py --model flux_lite_8b_alpha
```

Archived MLU590 GenEval100 score **0.70000**.
