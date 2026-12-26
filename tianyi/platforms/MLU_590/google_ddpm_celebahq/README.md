# Google DDPM CelebA-HQ on MLU590

This unconditional diffusion model generates 256 × 256 face images from noise. It uses the published FP32 U-Net and 1,000 steps with the checkpoint's DDPM scheduler. [Checkpoint](https://huggingface.co/google/ddpm-celebahq-256/tree/cd5c944777ea2668051904ead6cc120739b86c4d)

```bash
bash tianyi/platforms/MLU_590/google_ddpm_celebahq/run.sh --seed 42 --count 1 --output-dir /outputs/google_ddpm_celebahq
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model google_ddpm_celebahq
```

The evaluator generates 100 images with seeds 42–141 and runs Clean-FID 0.1.35 against the published FFHQ 256 trainval70k statistics. The archived FID was 166.8260 on MLU590 and 168.8603 on A100. [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
