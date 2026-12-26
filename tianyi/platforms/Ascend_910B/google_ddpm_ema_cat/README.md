# google/ddpm-ema-cat-256 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/google/ddpm-ema-cat-256) and [A100 settings](../../../models/google_ddpm_ema_cat/config.json).

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_ema_cat/run.sh --seed 42 --output-dir /outputs/google_ddpm_ema_cat
```

Evaluate seeds 42–141 against 300 [iNaturalist cat photos](../../../../evaluation/clean_fid/inaturalist_cats.csv) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_ema_cat
```
