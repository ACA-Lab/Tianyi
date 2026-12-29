# Stable Video Diffusion XT on Ascend 910B

[Stable Video Diffusion XT](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/tree/9e43909513c6714f1bc78bcb44d96e733cd242aa) generates 14 frames at 1024 × 576 and 7 fps from one image.

```sh
tianyi/platforms/Ascend_910B/stable_video_diffusion_xt/run.sh \
  --image /workspace/tianyi/models/stable_video_diffusion_xt/bear.jpg --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model stable_video_diffusion_xt
```

The mean across ten [VBench I2V](../../../../evaluation/vbench_i2v/) dimensions was **0.842437** on 15 images (A100 **0.842048**).
