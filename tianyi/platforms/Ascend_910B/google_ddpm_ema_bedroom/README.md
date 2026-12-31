# google/ddpm-ema-bedroom-256 on Ascend 910B

Generate one 256 × 256 image at a time with the [google/ddpm-ema-bedroom-256 checkpoint](https://huggingface.co/google/ddpm-ema-bedroom-256) and 1,000 FP32 steps.

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_ema_bedroom/run.sh --seed 42 --output-dir /outputs/google_ddpm_ema_bedroom
```

Compute Clean-FID and KID for seeds 42–141 against 300 [LSUN bedroom validation images](https://huggingface.co/datasets/RichardErkhov/LSUN). Inception runs on 910B in FP32.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_ema_bedroom
```
