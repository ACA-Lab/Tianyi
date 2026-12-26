# Arm Neural Super Sampling on MLU590

Arm NSS reconstructs an ordered sequence of rendered frames at 2× resolution from color, depth, motion, jitter and camera buffers. This runner uses the [NSS v1 high-quality FP32 checkpoint](https://huggingface.co/Arm/neural-super-sampling/tree/3dd6c4f054827a3d018330d5dfcd0b92e7d37974) and the PyTorch backend.

```sh
bash tianyi/platforms/MLU_590/arm_nss/run.sh \
    --test-dir /outputs/nss/test --output-dir /outputs/predicted
```

```sh
python3 evaluation/arm_nss/evaluate_MLU590.py --model arm_nss
```

The evaluator downloads the [official NSS test sequence](https://huggingface.co/datasets/Arm/neural-graphics-dataset/tree/927bc07a1ad28f2a59c3d957d6b2f9e0f036fadb). It reports Model Gym PSNR, SSIM and streaming tPSNR on the 100 frames in order.
