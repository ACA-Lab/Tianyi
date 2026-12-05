# Paragon V1.0 (M001806)

The [pinned checkpoint](https://huggingface.co/SG161222/Paragon_V1.0/tree/a14527663e4c65e4af9095008a9973db1b23d2f5) runs in FP16 at 512 × 512 with 30 Euler ancestral steps, guidance 7 and CLIP skip 2.

```bash
bash tianyi/platforms/MLU_590/paragon_v1_0/run.sh --prompt 'a photo of a bench' --output /outputs/paragon.png
python3 evaluation/geneval/evaluate_MLU590.py --model paragon_v1_0
```

The archived MLU590 GenEval100 score was **0.74375**. GenEval uses the first 100 official prompts and one generated image per prompt, with seeds 42–141.
