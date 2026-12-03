# google/ddpm-ema-church-256

M000742 generates unconditional 256 × 256 images using a U-Net with its DDPM scheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. [Frozen checkpoint](https://huggingface.co/google/ddpm-ema-church-256/tree/adb3310e276abf2c09ef3e2bb8b1946b47b1468d)

```bash
bash tianyi/models/google_ddpm_ema_church/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_ema_church
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_ema_church
```

The archived distribution test compared seeds 42–141 with the 300 original JPEGs in the LSUN outdoor church validation split. Clean-FID was **77.53493867815237**. Polynomial KID was **0.00901750761521468**. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
