# HunyuanPortrait

Animate a source portrait with the pose and expression from a driving video. The upstream pipeline generates a 512 × 512 crop with 25 denoising steps and pastes it onto the original portrait. The run uses one A100 with FP16 model weights. [Upstream source](https://github.com/Tencent-Hunyuan/HunyuanPortrait) · [Weights](https://huggingface.co/tencent/HunyuanPortrait)

Place the source image and driver under `outputs/` before launching.

Example inputs · [portrait.jpg](portrait.jpg) · [portrait-motion.mp4](portrait-motion.mp4)

```bash
GPU_ID=0 tianyi/models/hunyuan_portrait/run.sh \
  --image /workspace/tianyi/models/hunyuan_portrait/portrait.jpg --driver /workspace/tianyi/models/hunyuan_portrait/portrait-motion.mp4 \
  --output /outputs/hunyuan_portrait
```

The launcher uses `Dockerfile_a100_cu124`. The script fetches checkpoints from Hugging Face and writes `cropped.mp4` and `full_resolution.mp4`.
