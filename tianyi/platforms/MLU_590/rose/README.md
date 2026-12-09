# ROSE on MLU590

ROSE removes masked objects and their effects from video. The inference script downloads the ROSE transformer and the pinned Wan2.1-Fun-1.3B-InP components from Hugging Face. Use a white mask for regions to remove and black elsewhere.

## Inference

Put the source video and its matching mask in `outputs/` and run from the repository root.

```bash
MLU_CARD=0 tianyi/platforms/MLU_590/rose/run.sh \
    --video /outputs/input.mp4 --mask /outputs/mask.mp4 --output /outputs/removed.mp4
```

The default is 17 frames at 720 × 480, 50 denoising steps, FP16 and 15 fps output.

## Evaluation

```bash
MLU_CARD=0 python3 evaluation/rose_bench/evaluate_MLU590.py --model rose
```

The evaluator downloads the 60 ROSE-Bench triplets and uses frames 36–52. Results under `outputs/rose/` include the generated clips, per-frame and per-clip scores, and `evaluation_results.json`. Pass `--score-only` to score clips already in that output directory. The aligned MLU590 run scored 29.4241 dB PSNR, 0.90026 SSIM and 0.09551 LPIPS-Alex.

[Author code](https://github.com/Kunbyte-AI/ROSE) · [Checkpoint](https://huggingface.co/Kunbyte/ROSE) · [ROSE-Bench](https://huggingface.co/datasets/Kunbyte/ROSE-Dataset/tree/94159b52c62c914dbf86ab6be4cbae6039cae9aa/Benchmark)
