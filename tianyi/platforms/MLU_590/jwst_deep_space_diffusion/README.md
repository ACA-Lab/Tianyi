# JWST Deep Space Diffusion (M000438)

The [pinned Diffusers pipeline](../../../models/jwst_deep_space_diffusion/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/jwst_deep_space_diffusion/run.sh --prompt 'a photo of a bench' --output /outputs/jwst_deep_space_diffusion.png
python3 evaluation/geneval/evaluate_MLU590.py --model jwst_deep_space_diffusion
```

The archived MLU590 GenEval100 score was **0.69375**. The evaluation uses the first 100 official prompts and seeds 42–141.
