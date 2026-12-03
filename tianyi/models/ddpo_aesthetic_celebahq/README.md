# alkzar90/ddpo-aesthetic-celebahq-256

M000110 generates unconditional 256 × 256 images using a U-Net with its DDPM scheduler. Its A100 run used 50 inference steps, float16, one sample per call, and a CPU random generator. [Frozen checkpoint](https://huggingface.co/alkzar90/ddpo-aesthetic-celebahq-256/tree/2081566eda96977658627ecf1cc56985db04966b)

```bash
bash tianyi/models/ddpo_aesthetic_celebahq/run.sh --seed 42 --count 1 --output-dir outputs/ddpo_aesthetic_celebahq
python3 evaluation/clean_fid/evaluate.py --model ddpo_aesthetic_celebahq
```

The archived distribution test compared seeds 42–141 with the published FFHQ-256 Clean-FID mean and covariance for 70,000 portraits. Clean-FID was **281.9726482933618**. KID was not computed from the FFHQ summary statistics. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
