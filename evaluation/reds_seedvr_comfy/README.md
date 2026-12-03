# SeedVR2 Video Upscaler on REDS 027

```bash
GPU_ID=0 bash scripts/run_a100.sh a100-cu124-seedvr2-comfy \
    python -m evaluation.reds_seedvr_comfy.evaluate
```

This run uses the 100 consecutive frames in [REDS](https://seungjunnah.github.io/Datasets/reds.html)
validation clip 027 to measure temporal super-resolution on a complete clip.
The evaluator downloads the official 4× bicubic inputs and sharp references,
encodes the inputs losslessly at 24 fps and runs the author pipeline on one A100.
RGB PSNR and 7 × 7 uniform-window SSIM are averaged across all aligned frames
at 1280 × 720. The archived values are 21.114208042446336 dB and 0.5821201921183623.
