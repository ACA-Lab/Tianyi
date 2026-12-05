# Segmind Tiny SD (M001804)

The [pinned Diffusers pipeline](../../../models/tiny_sd/config.json) runs in FP16 at 512 × 512 with 50 DPM-Solver++ steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/tiny_sd/run.sh --prompt 'a photo of a bench' --output /outputs/tiny_sd.png
python3 evaluation/geneval/evaluate_MLU590.py --model tiny_sd
```

The archived MLU590 GenEval100 score was **0.68750**. The evaluation uses the first 100 official prompts and seeds 42–141.
