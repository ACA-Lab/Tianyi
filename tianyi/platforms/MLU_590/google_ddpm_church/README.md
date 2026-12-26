# Google DDPM Church on MLU590

This unconditional DDPM generates 256 × 256 outdoor church images. The published FP32 U-Net and DDPM scheduler run for 1,000 steps with one native MLU generator per seed. [Checkpoint](https://huggingface.co/google/ddpm-church-256/tree/5a1118b5a35e744d59a4215a8c72a4d7619b9e04)

```bash
bash tianyi/platforms/MLU_590/google_ddpm_church/run.sh --seed 42 --count 1 --output-dir /outputs/google_ddpm_church
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model google_ddpm_church
```

The evaluation generates 100 images and compares them with the complete 300-image LSUN church validation split. It preserves the JPEG bytes from the published LMDB archive. The archived Clean-FID was 76.1942 on MLU590 and 80.1294 on A100. [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
