# GTA5 Artwork Diffusion (M000912)

The [pinned Diffusers pipeline](../../../models/gta5_artwork_diffusion/config.json) runs in FP16 at 512 × 512 with 50 PNDM steps, guidance 7.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/gta5_artwork_diffusion/run.sh --prompt 'a photo of a bench' --output /outputs/gta5_artwork_diffusion.png
python3 evaluation/geneval/evaluate_MLU590.py --model gta5_artwork_diffusion
```

The archived MLU590 GenEval100 score was **0.61250**. The evaluation uses the first 100 official prompts and seeds 42–141.
