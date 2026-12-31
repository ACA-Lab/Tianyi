# google/ddpm-ema-church-256 on Ascend 910B

Generate one 256 × 256 image at a time with the [DDPM EMA Church checkpoint](https://huggingface.co/google/ddpm-ema-church-256) and 1,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_ema_church/run.sh --seed 42 --output-dir /outputs/google_ddpm_ema_church
```

Compute Clean-FID and KID on CPU for seeds 42–141 against 300 [LSUN outdoor church images](https://huggingface.co/datasets/RichardErkhov/LSUN).

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_ema_church
```
