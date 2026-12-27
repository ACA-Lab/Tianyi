# MotionCrafter on Ascend 910B

Estimate point maps and scene flow for the first eight frames. The runner downloads [MotionCrafter](https://huggingface.co/TencentARC/MotionCrafter), the [base VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema) and [Stable Video Diffusion XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt).

```bash
bash tianyi/platforms/Ascend_910B/motioncrafter/run.sh --video tianyi/models/motioncrafter/road-motion.mp4 --output /outputs/point_map.npz
```

Measure depth RMSE on [Sintel alley_1](https://huggingface.co/datasets/Alexhe101/sintel_eval).

```bash
python3 -m evaluation.sintel_motioncrafter.evaluate_ascend910b --model motioncrafter
```
