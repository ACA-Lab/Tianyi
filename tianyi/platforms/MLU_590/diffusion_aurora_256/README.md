# Diffusion Aurora 256 on MLU590

Diffusion Aurora is an unconditional DDPM that generates 256×256 aurora images. It uses the same official checkpoint and 1,000-step FP32 schedule on A100 and MLU590. [Checkpoint](https://huggingface.co/li-yan/diffusion-aurora-256/tree/a3e389abdf5bc4ca395a92e517454fb55e1e7d0b)

```bash
bash tianyi/platforms/MLU_590/diffusion_aurora_256/run.sh --seed 42 --count 1 --output-dir /outputs/diffusion_aurora_256
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model diffusion_aurora_256
```

Clean-FID and KID compare 100 generated images with center crops from 110 [Wikimedia Commons photographs](../../../../evaluation/clean_fid/aurora_photos.csv). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
