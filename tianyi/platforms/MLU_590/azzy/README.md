# Azzy (M000944)

The [pinned Diffusers pipeline](../../../models/azzy/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/azzy/run.sh --prompt 'a photo of a bench' --output /outputs/azzy.png
python3 evaluation/geneval/evaluate_MLU590.py --model azzy
```

The archived MLU590 GenEval100 score was **0.67500**. The evaluation uses the first 100 official prompts and seeds 42–141.
