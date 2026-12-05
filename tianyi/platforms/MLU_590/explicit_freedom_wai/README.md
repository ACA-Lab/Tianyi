# Explicit Freedom WAI (M001945)

The [pinned SDXL pipeline](../../../models/explicit_freedom_wai/config.json) runs in FP16 at 512 × 512 with 50 Euler steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/explicit_freedom_wai/run.sh --prompt 'a photo of a bench' --output /outputs/explicit_freedom_wai.png
python3 evaluation/geneval/evaluate_MLU590.py --model explicit_freedom_wai
```

The archived MLU590 GenEval100 score was **0.83750**. The evaluation uses the first 100 official prompts and seeds 42–141.
