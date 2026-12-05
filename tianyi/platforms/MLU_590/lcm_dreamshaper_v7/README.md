# LCM Dreamshaper v7 (M001871)

The [pinned pipeline](../../../models/lcm_dreamshaper_v7/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 LCM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/lcm_dreamshaper_v7/run.sh --prompt 'a photo of a bench' --output /outputs/lcm_dreamshaper_v7.png
python3 evaluation/geneval/evaluate_MLU590.py --model lcm_dreamshaper_v7
```

Archived MLU590 GenEval100 score **0.77500**.
