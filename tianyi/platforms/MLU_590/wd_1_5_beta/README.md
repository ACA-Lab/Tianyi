# Waifu Diffusion 1.5 Beta (M002189)

The [model and Anime2 VAE revisions](../../../models/wd_1_5_beta/config.json) run in FP16 at 768 × 768 with 40 PNDM steps and guidance 7.

```bash
bash tianyi/platforms/MLU_590/wd_1_5_beta/run.sh --prompt 'a photo of a bench' --output /outputs/waifu.png
python3 evaluation/geneval/evaluate_MLU590.py --model wd_1_5_beta
```

The archived MLU590 GenEval100 score was **0.68750**. The evaluation uses the first 100 official prompts and seeds 42–141.
