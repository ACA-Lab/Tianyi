# Stable Video Diffusion Img2Vid on Ascend 910B

[Stable Video Diffusion](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid/tree/9cf024d5bfa8f56622af86c884f26a52f6676f2e) generates 14 frames at 1024 × 576 and 7 fps from one image.

```sh
tianyi/platforms/Ascend_910B/stable_video_diffusion_img2vid/run.sh \
  --image /workspace/tianyi/models/stable_video_diffusion_img2vid/bear.jpg --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model stable_video_diffusion_img2vid
```

The mean across ten [VBench I2V](../../../../evaluation/vbench_i2v/) dimensions was **0.783792** on 15 images (A100 **0.782690**).
