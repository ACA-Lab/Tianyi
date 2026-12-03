# google/ddpm-ema-celebahq-256

M000741 generates unconditional 256 × 256 images using a U-Net with its DDPM scheduler. Its A100 run used 1,000 inference steps, float32, one sample per call, and a CUDA random generator. [Frozen checkpoint](https://huggingface.co/google/ddpm-ema-celebahq-256/tree/4cb6117472e6e4f45c5afe606b101858c27c3802)

```bash
bash tianyi/models/google_ddpm_ema_celebahq/run.sh --seed 42 --count 1 --output-dir outputs/google_ddpm_ema_celebahq
python3 evaluation/clean_fid/evaluate.py --model google_ddpm_ema_celebahq
```

The archived distribution test compared seeds 42–141 with the published FFHQ-256 Clean-FID mean and covariance for 70,000 portraits. Clean-FID was **158.9096873069595**. KID was not computed from the FFHQ summary statistics. [Evaluation protocol](../../../evaluation/clean_fid/README.md)
