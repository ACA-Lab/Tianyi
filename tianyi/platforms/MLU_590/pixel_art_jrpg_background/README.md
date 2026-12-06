# Pixel-Art JRPG Background Generator on MLU590

This unconditional diffusion model generates 128 × 128 pixel-art backgrounds. It uses the published FP32 U-Net and DDIM scheduler for 256 denoising steps. The inference script downloads the pinned checkpoint. [Checkpoint](https://huggingface.co/ayhant/Pixel-Art-JRPG-Background-Generator/tree/5e3c0b872db2145de28162e3f3b53024b3892c0f)

```bash
bash tianyi/platforms/MLU_590/pixel_art_jrpg_background/run.sh --seed 42 --count 1 --output-dir /outputs/pixel_art_jrpg_background
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model pixel_art_jrpg_background
```

The evaluation uses seeds 42–141 and the same 20 Pixilart references as A100. Clean-FID 0.1.35 reports FID and KID in `outputs/pixel_art_jrpg_background/clean_fid_mlu590/metrics.json`. The exploratory FID was 328.9096 on MLU590 and 324.1465 on A100. [Reference data and scoring](../../../../evaluation/clean_fid/README.md)
