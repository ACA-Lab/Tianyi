# Realistic Vision V4.0 (M001811)

The [pinned pipeline](../../../models/realistic_vision_v4_0/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 DEIS steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/realistic_vision_v4_0/run.sh --prompt 'a photo of a bench' --output /outputs/realistic_vision_v4_0.png
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_vision_v4_0
```

Archived MLU590 GenEval100 score **0.85000**.
