# Google DDPM EMA Church on MLU590

This model uses the published exponential-moving-average checkpoint to generate 256 × 256 outdoor church images. Its FP32 U-Net runs on MLU590 with the checkpoint's DDPM scheduler and 1,000 denoising steps. [Checkpoint](https://huggingface.co/google/ddpm-ema-church-256/tree/adb3310e276abf2c09ef3e2bb8b1946b47b1468d)

```bash
bash tianyi/platforms/MLU_590/google_ddpm_ema_church/run.sh --seed 42 --count 1 --output-dir /outputs/google_ddpm_ema_church
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model google_ddpm_ema_church
```

The evaluator uses seeds 42–141 and the same 300 LSUN church validation images as A100. Clean-FID scored the archived MLU590 run at 74.6960, compared with 77.5349 on A100. [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
