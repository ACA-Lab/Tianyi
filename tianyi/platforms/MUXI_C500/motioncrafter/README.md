# MotionCrafter on MetaX C500

[MotionCrafter](https://huggingface.co/TencentARC/MotionCrafter) estimates 3D point maps and scene flow from a monocular video. The [deterministic pipeline](../../../models/motioncrafter/infer.py) runs the UNet in FP16 and the geometry and motion VAE in FP32.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads MotionCrafter, [Stable Video Diffusion](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt) and the [base VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema) from Hugging Face.

Place a video at `outputs/input.mp4`. The default run reads the first eight frames, resizes and center-crops them to 320 × 576, and processes them together with seed 42.

```sh
bash tianyi/platforms/MUXI_C500/motioncrafter/run.sh \
  --video /outputs/input.mp4 --output /outputs/point_map.npz
```

## Evaluation

The [Sintel diagnostic](../../../../evaluation/sintel_motioncrafter/README.md) fits a scale and offset to the predicted depth for each frame of `alley_1` and reports the mean RMSE in inverse-disparity units.

```sh
python3 -m evaluation.sintel_motioncrafter.evaluate_MUXIC500 --model motioncrafter
```
