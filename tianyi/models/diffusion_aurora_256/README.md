# Diffusion Aurora 256

Generate 256 × 256 aurora images with the published FP32 U-Net and DDPM scheduler. The original A100 inference used 1,000 steps and a CUDA generator for each seed. [Checkpoint](https://huggingface.co/li-yan/diffusion-aurora-256/tree/a3e389abdf5bc4ca395a92e517454fb55e1e7d0b)

```sh
bash tianyi/models/diffusion_aurora_256/run.sh --seed 42 --output-dir /outputs/diffusion_aurora_256
python3 evaluation/clean_fid/evaluate.py --model diffusion_aurora_256
```

The 100 generated images scored **160.08478709027193 FID** and **0.06506108094618053 KID** against 110 ground-level aurora photos cropped to 256 × 256. [Evaluation](../../../evaluation/clean_fid/README.md) · [Photographer credits](../../../evaluation/clean_fid/aurora_photos.csv)
