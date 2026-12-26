# Stable Video Diffusion XT on MetaX C500

Stable Video Diffusion XT animates a still image. The C500 launcher uses the A100 FP16 pipeline and CPU offload. The evaluation profile generates 14 frames at 1024 × 576 and 7 fps with 20 Euler steps, motion bucket 127, noise augmentation 0.02, and a seeded CPU generator. Both platforms use the same MP4 encoder settings. [Published checkpoint](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/tree/9e43909513c6714f1bc78bcb44d96e733cd242aa)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned checkpoint from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/stable_video_diffusion_xt/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/stable_video_diffusion_xt/run.sh \
  --image /workspace/tianyi/models/stable_video_diffusion_xt/bear.jpg --seed 42 \
  --output /outputs/animation.mp4
```

## Evaluation

The ten-dimension VBench-I2V mean over the same 15 conditions was **0.861852** on C500 and **0.842020** on A100. [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_video_diffusion_xt
```
