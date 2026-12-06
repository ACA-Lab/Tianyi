# Google DDPM EMA Cat on MLU590

Google DDPM EMA Cat uses the exponential moving average of the weights from LSUN Cat training. It generates 256×256 images using the published EMA checkpoint and a 1,000-step DDPM schedule in FP32. [Checkpoint](https://huggingface.co/google/ddpm-ema-cat-256/tree/9517646c0efb301d44709f2e294f1548a6fdc408)

```bash
bash tianyi/platforms/MLU_590/google_ddpm_ema_cat/run.sh --seed 42 --count 1 --output-dir /outputs/google_ddpm_ema_cat
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model google_ddpm_ema_cat
```

Clean-FID and KID compare 100 generated images with 300 [iNaturalist cat photos](../../../../evaluation/clean_fid/inaturalist_cats.csv). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
