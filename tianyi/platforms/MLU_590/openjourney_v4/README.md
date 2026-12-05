# Openjourney v4 (M001602)

The [pinned pipeline](../../../models/openjourney_v4/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/openjourney_v4/run.sh --prompt 'a photo of a bench' --output /outputs/openjourney_v4.png
python3 evaluation/geneval/evaluate_MLU590.py --model openjourney_v4
```

Archived MLU590 GenEval100 score **0.73125**.
