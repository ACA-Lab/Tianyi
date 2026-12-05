# Realistic Skin Style (M001854)

The [pinned Diffusers pipeline](../../../models/realistic_skin_style/config.json) runs in FP16 at 512 × 512 with 50 DDIM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/realistic_skin_style/run.sh --prompt 'a photo of a bench' --output /outputs/realistic_skin_style.png
python3 evaluation/geneval/evaluate_MLU590.py --model realistic_skin_style
```

The archived MLU590 GenEval100 score was **0.46250**. The evaluation uses the first 100 official prompts and seeds 42–141.
