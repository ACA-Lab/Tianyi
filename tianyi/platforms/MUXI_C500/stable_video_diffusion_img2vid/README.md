# Stable Video Diffusion Img2Vid on MetaX C500

Stable Video Diffusion animates a still image into a short video. The C500 launcher reuses the A100 FP16 pipeline and CPU offload. It generates 14 frames at 1024 × 576 and 7 fps using 20 Euler steps, motion bucket 127, and a seeded CPU generator. Both platforms use the same MP4 encoding settings. [Published checkpoint](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid/tree/9cf024d5bfa8f56622af86c884f26a52f6676f2e)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned Diffusers components from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/stable_video_diffusion_img2vid/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/stable_video_diffusion_img2vid/run.sh \
  --image /workspace/tianyi/models/stable_video_diffusion_img2vid/bear.jpg --seed 42 \
  --output /outputs/animation.mp4
```

## Evaluation

The ten-dimension VBench-I2V mean over the same 15 conditions was **0.782661** on C500 and **0.782658** on A100. [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_video_diffusion_img2vid
```
