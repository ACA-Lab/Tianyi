# Tron Legacy Diffusion (M000439)

The [pinned Diffusers pipeline](../../../models/tron_legacy_diffusion/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/tron_legacy_diffusion/run.sh --prompt 'a photo of a bench' --output /outputs/tron_legacy_diffusion.png
python3 evaluation/geneval/evaluate_MLU590.py --model tron_legacy_diffusion
```

The archived MLU590 GenEval100 score was **0.60000**. The evaluation uses the first 100 official prompts and seeds 42–141.
