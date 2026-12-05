# Dreamlike Diffusion 1.0 (M000531)

The [pinned Diffusers pipeline](../../../models/dreamlike_diffusion_1_0/config.json) runs in FP16 at 512 × 512 with 50 DDIM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/dreamlike_diffusion_1_0/run.sh --prompt 'a photo of a bench' --output /outputs/dreamlike.png
python3 evaluation/geneval/evaluate_MLU590.py --model dreamlike_diffusion_1_0
```

The archived MLU590 GenEval100 score was **0.68750**. The evaluation uses the first 100 official prompts and seeds 42–141.
