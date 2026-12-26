# Stable Video Diffusion XT on MLU590

Stable Video Diffusion XT animates a still image. This FP16 checkpoint runs on one MLU590 and generates 14 frames at 1024 × 576 in 20 steps. The default uses motion bucket 127 and writes H.264 video at 7 FPS. [Checkpoint](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/tree/9e43909513c6714f1bc78bcb44d96e733cd242aa) · [Settings](../../../models/stable_video_diffusion_xt/config.json)

Example input · [bear.jpg](../../../models/stable_video_diffusion_xt/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/stable_video_diffusion_xt/run.sh \
  --image /workspace/tianyi/models/stable_video_diffusion_xt/bear.jpg --seed 42 \
  --output /outputs/svd-xt/clip.mp4
```

The official 15-image VBench I2V run scored **0.842194** on MLU590 and **0.842048** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model stable_video_diffusion_xt
```
