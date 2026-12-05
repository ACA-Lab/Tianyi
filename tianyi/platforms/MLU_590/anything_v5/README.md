# Anything v5 (M001943)

The [pinned pipeline](../../../models/anything_v5/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/anything_v5/run.sh --prompt 'a photo of a bench' --output /outputs/anything_v5.png
python3 evaluation/geneval/evaluate_MLU590.py --model anything_v5
```

Archived MLU590 GenEval100 score **0.74375**.
