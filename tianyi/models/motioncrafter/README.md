# MotionCrafter

The deterministic MotionCrafter pipeline predicts point maps and scene flow from a monocular video on one A100. The archived run processed eight frames at 320 × 576 with seed 42. The launcher fetches the pinned deterministic UNet, geometry-motion VAE, and SVD components. [Checkpoint and license](https://huggingface.co/TencentARC/MotionCrafter/tree/fc7b18d5657184607bf4501b02d64ada7540b4e3)

Example input · [road-motion.mp4](road-motion.mp4)

```sh
bash tianyi/models/motioncrafter/run.sh --video /workspace/tianyi/models/motioncrafter/road-motion.mp4 --output /outputs/point_map.npz
python3 evaluation/sintel_motioncrafter/evaluate.py --model motioncrafter
```

Mean scale-shift RMSE was **0.2616516165** on the eight-frame Sintel `alley_1` diagnostic. [Evaluation protocol](../../../evaluation/sintel_motioncrafter/README.md)
