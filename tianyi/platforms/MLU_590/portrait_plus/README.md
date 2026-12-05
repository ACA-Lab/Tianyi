# Portrait+ (M002232)

The [pinned pipeline](../../../models/portrait_plus/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/portrait_plus/run.sh --prompt 'a photo of a bench' --output /outputs/portrait_plus.png
python3 evaluation/geneval/evaluate_MLU590.py --model portrait_plus
```

Archived MLU590 GenEval100 score **0.53125**.
