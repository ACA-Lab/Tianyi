# Stable Video Diffusion Img2Vid on MLU590

Stable Video Diffusion animates a still image. This FP16 checkpoint runs on one MLU590 and generates 14 frames at 1024 × 576 in 20 steps. The default uses motion bucket 127 and writes H.264 video at 7 FPS. [Checkpoint](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid/tree/9cf024d5bfa8f56622af86c884f26a52f6676f2e) · [Settings](../../../models/stable_video_diffusion_img2vid/config.json)

Example input · [bear.jpg](../../../models/stable_video_diffusion_img2vid/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/stable_video_diffusion_img2vid/run.sh \
  --image /workspace/tianyi/models/stable_video_diffusion_img2vid/bear.jpg --seed 42 \
  --output /outputs/svd/clip.mp4
```

The official 15-image VBench I2V run scored **0.782600** on MLU590 and **0.782690** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model stable_video_diffusion_img2vid
```
