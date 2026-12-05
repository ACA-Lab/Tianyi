# Ekmix Diffusion (M000578)

The [pinned Diffusers pipeline](../../../models/ekmix_diffusion/config.json) runs in FP16 at 512 × 512 with 50 DDIM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/ekmix_diffusion/run.sh --prompt 'a photo of a bench' --output /outputs/ekmix_diffusion.png
python3 evaluation/geneval/evaluate_MLU590.py --model ekmix_diffusion
```

The archived MLU590 GenEval100 score was **0.72500**. The evaluation uses the first 100 official prompts and seeds 42–141.
