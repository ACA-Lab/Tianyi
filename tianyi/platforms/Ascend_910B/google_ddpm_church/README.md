# google/ddpm-church-256 on Ascend 910B

Sample with the [Hugging Face checkpoint](https://huggingface.co/google/ddpm-church-256) in 1,000 steps per image.

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_church/run.sh --seed 42 --output-dir /outputs/google_ddpm_church
```

Evaluate seeds 42–141 against 300 [LSUN validation images](https://huggingface.co/datasets/RichardErkhov/LSUN) from the church outdoor category with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_church
```
