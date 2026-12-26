# ROSE-Bench paired video removal

[ROSE-Bench](https://huggingface.co/datasets/Kunbyte/ROSE-Dataset/tree/94159b52c62c914dbf86ab6be4cbae6039cae9aa/Benchmark) contains 60 paired input, mask and reference clips across six removal categories. This A100 evaluation uses all triplets and selects frames 36–52 from each clip. OpenCV resizes the clips to 720 × 480 and writes lossless input, mask and reference clips. Inference uses an empty prompt, 50 steps, FP16 and seeds 42–101.

```bash
GPU_ID=0 scripts/run_a100.sh a100-cu124-rose \
  python -m evaluation.rose_bench.evaluate --work-dir /outputs/rose-bench
```

Pass `--score-only` to evaluate existing MP4 files under `generated/<category>/example-<n>.mp4`. The scorer writes full-frame RGB PSNR, scikit-image SSIM and LPIPS-Alex 0.1 per frame and per clip, then averages the clip scores equally. The archived run scored **29.483063735664484 dB PSNR**, **0.8998070618004765 SSIM** and **0.09502250347651688 LPIPS** across 1,020 frames. [Paper](https://openreview.net/pdf?id=xTWWKMxY1x)

## MetaX C500

~~~sh
python3 -m evaluation.rose_bench.evaluate_MUXIC500
~~~

The same 60 triplets use the shared C500 image. Scoring runs on CPU and produced **29.34904 dB PSNR**, **0.900799 SSIM** and **0.095098 LPIPS** across all 1,020 frames. [C500 inference](../../tianyi/platforms/MUXI_C500/rose/README.md)
