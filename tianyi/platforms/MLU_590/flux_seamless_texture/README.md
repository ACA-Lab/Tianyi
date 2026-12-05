# FLUX Seamless Texture (M000724)

The [pinned LoRA](../../../models/flux_seamless_texture/config.json) runs with FLUX.1-dev at 512 × 512, 50 steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/flux_seamless_texture/run.sh --prompt 'a photo of a bench' --output /outputs/flux_seamless_texture.png
python3 evaluation/geneval/evaluate_MLU590.py --model flux_seamless_texture
```

Archived MLU590 GenEval100 score **0.73125**.
