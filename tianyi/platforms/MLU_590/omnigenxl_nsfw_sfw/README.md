# OmniGenXL (M001947)

The [pinned SDXL pipeline](../../../models/omnigenxl_nsfw_sfw/config.json) runs in FP16 at 512 × 512 with 50 Euler steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/omnigenxl_nsfw_sfw/run.sh --prompt 'a photo of a bench' --output /outputs/omnigenxl_nsfw_sfw.png
python3 evaluation/geneval/evaluate_MLU590.py --model omnigenxl_nsfw_sfw
```

The archived MLU590 GenEval100 score was **0.85000**. The evaluation uses the first 100 official prompts and seeds 42–141.
