# AbyssOrangeMix2 (M002227)

The [pinned Diffusers pipeline](../../../models/abyss_orange_mix_2/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/abyss_orange_mix_2/run.sh --prompt 'a photo of a bench' --output /outputs/abyss_orange_mix_2.png
python3 evaluation/geneval/evaluate_MLU590.py --model abyss_orange_mix_2
```

The archived MLU590 GenEval100 score was **0.69375**. The evaluation uses the first 100 official prompts and seeds 42–141.
