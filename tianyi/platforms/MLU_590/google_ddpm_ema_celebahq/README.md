# Google DDPM EMA CelebA-HQ on MLU590

This DDPM generates 256 × 256 face images with the released exponential-moving-average checkpoint. The MLU590 launcher runs its FP32 U-Net and published scheduler for 1,000 denoising steps. [Checkpoint](https://huggingface.co/google/ddpm-ema-celebahq-256/tree/4cb6117472e6e4f45c5afe606b101858c27c3802)

```bash
bash tianyi/platforms/MLU_590/google_ddpm_ema_celebahq/run.sh --seed 42 --count 1 --output-dir /outputs/google_ddpm_ema_celebahq
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model google_ddpm_ema_celebahq
```

The evaluator runs the same 100 seeds as A100 and compares the outputs with the published FFHQ 256 trainval70k statistics. It reports a Clean-FID score of 151.8453 for the archived MLU590 run, compared with 158.9097 on A100. [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
