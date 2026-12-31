# google/ddpm-ema-cat-256 on Ascend 910B

Generate one 256 × 256 image at a time with the [DDPM EMA Cat checkpoint](https://huggingface.co/google/ddpm-ema-cat-256) and 1,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_ema_cat/run.sh --seed 42 --output-dir /outputs/google_ddpm_ema_cat
```

Compute Clean-FID and KID on CPU for seeds 42–141 against 300 [iNaturalist cat photos](../../../../evaluation/clean_fid/inaturalist_cats.csv).

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_ema_cat
```
