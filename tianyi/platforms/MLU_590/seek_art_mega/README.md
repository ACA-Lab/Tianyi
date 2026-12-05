# seek.art MEGA (M000411)

The [pinned Diffusers pipeline](../../../models/seek_art_mega/config.json) runs in FP16 at 512 × 512 with 50 DDIM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/seek_art_mega/run.sh --prompt 'a photo of a bench' --output /outputs/seek_art_mega.png
python3 evaluation/geneval/evaluate_MLU590.py --model seek_art_mega
```

The archived MLU590 GenEval100 score was **0.76875**. The evaluation uses the first 100 official prompts and seeds 42–141.
