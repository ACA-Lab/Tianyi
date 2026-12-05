# Juggernaut XL Lightning (M001757)

The [pinned SDXL pipeline](../../../models/juggernaut_xl_lightning/config.json) runs in FP16 at 512 × 512 with 50 Euler steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/juggernaut_xl_lightning/run.sh --prompt 'a photo of a bench' --output /outputs/juggernaut_xl_lightning.png
python3 evaluation/geneval/evaluate_MLU590.py --model juggernaut_xl_lightning
```

The archived MLU590 GenEval100 score was **0.82500**. The evaluation uses the first 100 official prompts and seeds 42–141.
