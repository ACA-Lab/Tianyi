# BizGen (M001616)

The [pinned SDXL pipeline](../../../models/bizgen/config.json) runs in FP16 at 512 × 512 with 50 Euler steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/bizgen/run.sh --prompt 'a photo of a bench' --output /outputs/bizgen.png
python3 evaluation/geneval/evaluate_MLU590.py --model bizgen
```

The archived MLU590 GenEval100 score was **0.82500**. The evaluation uses the first 100 official prompts and seeds 42–141.
