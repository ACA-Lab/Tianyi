# SeedVR2 still-image restoration on REDS

```bash
GPU_ID=0 bash scripts/run_a100.sh a100-cu124-seedvr2-comfy-stills \
    python -m evaluation.reds_seedvr100.evaluate
```

The 100 image pairs come from frames 10–19 of the first ten sequences in
[REDS validation](https://seungjunnah.github.io/Datasets/reds.html). One A100
restores each low-resolution image independently. FFmpeg scores PSNR and
SSIM in planar RGB at 1280 × 720, then averages the ten sequence means.
The evaluator also scores a Pillow bicubic interpolation baseline. The
archived model scores are 25.4610 dB PSNR and 0.73016016 SSIM.
