# google/ddpm-church-256

M000737 generates unconditional 256 × 256 images using a U-Net with its DDPM scheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. [Frozen checkpoint](https://huggingface.co/google/ddpm-church-256/tree/5a1118b5a35e744d59a4215a8c72a4d7619b9e04)

```bash
bash tianyi/models/google_ddpm_church/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_church
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_church
```

The archived distribution test compared seeds 42–141 with the 300 original JPEGs in the LSUN outdoor church validation split. Clean-FID was **80.12943628209024**. Polynomial KID was **0.00974143824968437**. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
