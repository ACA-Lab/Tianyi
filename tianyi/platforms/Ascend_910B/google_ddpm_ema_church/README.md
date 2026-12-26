# google/ddpm-ema-church-256 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/google/ddpm-ema-church-256) and [A100 settings](../../../models/google_ddpm_ema_church/config.json).

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_ema_church/run.sh --seed 42 --output-dir /outputs/google_ddpm_ema_church
```

Evaluate seeds 42–141 against 300 [LSUN validation images](https://huggingface.co/datasets/RichardErkhov/LSUN) from the church outdoor category with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_ema_church
```
