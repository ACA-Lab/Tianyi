# FLUX 2D Game Assets (M000722)

The [pinned LoRA](../../../models/flux_2d_game_assets/config.json) runs with FLUX.1-dev at 512 × 512, 50 steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/flux_2d_game_assets/run.sh --prompt 'a photo of a bench' --output /outputs/flux_2d_game_assets.png
python3 evaluation/geneval/evaluate_MLU590.py --model flux_2d_game_assets
```

Archived MLU590 GenEval100 score **0.56875**.
