# ChilloutMix (M002250)

The [pinned Diffusers pipeline](../../../models/chilloutmix_windwhinny/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/chilloutmix_windwhinny/run.sh --prompt 'a photo of a bench' --output /outputs/chilloutmix_windwhinny.png
python3 evaluation/geneval/evaluate_MLU590.py --model chilloutmix_windwhinny
```

The archived MLU590 GenEval100 score was **0.74375**. The evaluation uses the first 100 official prompts and seeds 42–141.
