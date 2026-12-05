# epiCRealism (M000583)

The [pinned Diffusers pipeline](../../../models/epic_realism/config.json) runs in FP16 at 512 × 512 with 50 DDIM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/epic_realism/run.sh --prompt 'a photo of a bench' --output /outputs/epic_realism.png
python3 evaluation/geneval/evaluate_MLU590.py --model epic_realism
```

The archived MLU590 GenEval100 score was **0.79375**. The evaluation uses the first 100 official prompts and seeds 42–141.
