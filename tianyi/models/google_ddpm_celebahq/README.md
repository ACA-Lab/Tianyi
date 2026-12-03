# google/ddpm-celebahq-256

M000736 generates unconditional 256 × 256 images using a U-Net with its DDPM scheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. [Frozen checkpoint](https://huggingface.co/google/ddpm-celebahq-256/tree/cd5c944777ea2668051904ead6cc120739b86c4d)

```bash
bash tianyi/models/google_ddpm_celebahq/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_celebahq
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_celebahq
```

The archived distribution test compared seeds 42–141 with the published FFHQ-256 Clean-FID mean and covariance for 70,000 portraits. Clean-FID was **168.8603116842819**. KID was not computed from the FFHQ summary statistics. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
