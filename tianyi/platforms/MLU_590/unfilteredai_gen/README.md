# UnfilteredAI NSFW-gen (M002111)

The [pinned pipeline](../../../models/unfilteredai_gen/config.json) uses FP16 with an FP32 VAE, 512 × 512, 50 Euler ancestral steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/unfilteredai_gen/run.sh --prompt 'a photo of a bench' --output /outputs/unfilteredai_gen.png
python3 evaluation/geneval/evaluate_MLU590.py --model unfilteredai_gen
```

Archived MLU590 GenEval100 score **0.80000**.
