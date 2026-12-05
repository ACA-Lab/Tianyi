# Latent 32 GA-8 (M001142)

MLU runs the original 1,000-step DDPM in FP32 with an MLU generator and TF32 disabled.

```bash
bash tianyi/platforms/MLU_590/latent_32_ga8/run.sh --seed 42 --output-dir /outputs/synthetic
python3 evaluation/clean_fid/evaluate_MLU590.py --model latent_32_ga8
```

The archived evaluation compared 100 generated previews with 100 fixed IMDB 2.0 references and scored **249.447557 FID** and **0.285340 KID**.
