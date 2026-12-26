# MotionCrafter on MLU590

MotionCrafter estimates 3D point maps and scene flow from a monocular video.
This entry uses the deterministic UNet and SVD components in FP16 and the
geometry-motion VAE in FP32.
[Model](https://huggingface.co/TencentARC/MotionCrafter/tree/fc7b18d5657184607bf4501b02d64ada7540b4e3)

## Inference

```sh
bash tianyi/platforms/MLU_590/motioncrafter/run.sh \
    --video /workspace/input.mp4 --output /outputs/point_map.npz
```

## Evaluation

```sh
python3 evaluation/sintel_motioncrafter/evaluate_MLU590.py --model motioncrafter
```

The evaluator downloads the Sintel `alley_1` clip and disparity, then measures
scale-shift RMSE on the first eight frames at 320 × 576.
[Scoring protocol](../../../../evaluation/sintel_motioncrafter/README.md)
