# Fluently XL v4 (M000672)

The [pinned SDXL pipeline](../../../models/fluently_xl_v4/config.json) runs in FP16 at 512 × 512 with 50 Euler ancestral steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/fluently_xl_v4/run.sh --prompt 'a photo of a bench' --output /outputs/fluently_xl_v4.png
python3 evaluation/geneval/evaluate_MLU590.py --model fluently_xl_v4
```

The archived MLU590 GenEval100 score was **0.82500**. The evaluation uses the first 100 official prompts and seeds 42–141.
