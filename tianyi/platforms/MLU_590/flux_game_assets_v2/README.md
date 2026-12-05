# FLUX Game Assets v2 (M000723)

The [pinned LoRA](../../../models/flux_game_assets_v2/config.json) runs with FLUX.1-dev at 512 × 512, 50 steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/flux_game_assets_v2/run.sh --prompt 'a photo of a bench' --output /outputs/flux_game_assets_v2.png
python3 evaluation/geneval/evaluate_MLU590.py --model flux_game_assets_v2
```

Archived MLU590 GenEval100 score **0.81250**.
