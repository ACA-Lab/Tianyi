# Bad Artist textual inversion (M001341)

The [pinned embedding](../../../models/bad_artist/config.json) is loaded into Valorant Diffusion in FP16 with CLIP skip 2.

```bash
bash tianyi/platforms/MLU_590/bad_artist/run.sh --prompt 'a photo of a bench' --output /outputs/bad_artist.png
python3 evaluation/geneval/evaluate_MLU590.py --model bad_artist
```

Archived MLU590 GenEval100 score **0.59375**.
