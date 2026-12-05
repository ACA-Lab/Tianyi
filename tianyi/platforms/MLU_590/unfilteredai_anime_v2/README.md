# UnfilteredAI Anime v2 (M002113)

The [pinned SDXL pipeline](../../../models/unfilteredai_anime_v2/config.json) runs in FP16 at 512 × 512 with 50 Euler ancestral steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/unfilteredai_anime_v2/run.sh --prompt 'a photo of a bench' --output /outputs/unfilteredai_anime_v2.png
python3 evaluation/geneval/evaluate_MLU590.py --model unfilteredai_anime_v2
```

The archived MLU590 GenEval100 score was **0.80000**. The evaluation uses the first 100 official prompts and seeds 42–141.
