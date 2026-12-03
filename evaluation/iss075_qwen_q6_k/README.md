# ISS075 two-layer reconstruction

The evaluator downloads ten public-domain NASA/JSC ISS075 photographs and
decomposes them at their original aspect ratios with seeds 42–51. It
composites both layers over black and measures normalized RGB MAE against
the original resized with Lanczos. It also reports PSNR and Gaussian SSIM
on black and white backgrounds. The archived mean black-matte MAE was
**0.02875463642280735**.

```sh
bash scripts/run_a100.sh a100-cu124-qwen-layered python \
  -m evaluation.iss075_qwen_q6_k.evaluate
```

Pass `--score-only` to score the layers already saved in the output directory.
