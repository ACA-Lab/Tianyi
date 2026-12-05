# SD 1.5 DALLE-2 (M001895)

The [pinned pipeline](../../../models/sd15_dalle2/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 PNDM steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/sd15_dalle2/run.sh --prompt 'a photo of a bench' --output /outputs/sd15_dalle2.png
python3 evaluation/geneval/evaluate_MLU590.py --model sd15_dalle2
```

Archived MLU590 GenEval100 score **0.69375**.
