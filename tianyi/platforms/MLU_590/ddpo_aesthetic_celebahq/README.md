# DDPO Aesthetic CelebA-HQ 256 on MLU590

This unconditional diffusion model generates 256 × 256 face images. It runs the U-Net in FP16 with the checkpoint's DDPM scheduler and 50 denoising steps. It uses a seeded CPU generator for the noise, as on A100, and runs the denoiser on MLU590. The inference script downloads the pinned checkpoint and scheduler. [Hugging Face](https://huggingface.co/alkzar90/ddpo-aesthetic-celebahq-256/tree/2081566eda96977658627ecf1cc56985db04966b)

```bash
bash tianyi/platforms/MLU_590/ddpo_aesthetic_celebahq/run.sh --seed 42 --count 1 --output-dir /outputs/ddpo_aesthetic_celebahq
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model ddpo_aesthetic_celebahq
```

The evaluation generates 100 images with seeds 42–141. The shared image runs the A100 evaluation's CPU scorer, Clean-FID 0.1.35, against the published FFHQ 256 trainval70k statistics. Images and `metrics.json` go to `outputs/ddpo_aesthetic_celebahq/clean_fid_mlu590/`. The verified MLU590 run scored 281.9861 FID, compared with 281.9726 on A100. [FFHQ reference statistics](https://www.cs.cmu.edu/~clean-fid/stats/ffhq_clean_trainval70k_256.npz)
