# VDO Stable Video Diffusion XT 1.1 on MetaX C500

This Stable Video Diffusion XT 1.1 checkpoint turns a still image into a short video. C500 uses the A100 FP16 pipeline, bicubic conditioning resize, CPU offload, and UNet forward chunking. It emits 25 frames at 1024 × 576 and 6 fps with 25 Euler steps and a seeded CPU generator. Both platforms use the same MP4 encoder settings. [Published checkpoint](https://huggingface.co/vdo/stable-video-diffusion-img2vid-xt-1-1/tree/365cd94d4854b542059e410225a87dfe8dbcbcfb)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers checkpoint from Hugging Face on the first run. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/vdo_svd_xt_1_1/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/vdo_svd_xt_1_1/run.sh \
  --image /workspace/tianyi/models/vdo_svd_xt_1_1/bear.jpg --seed 42 \
  --output /outputs/animation.mp4
```

## Evaluation

The ten-dimension VBench-I2V mean over the same 15 conditions was **0.842221** on C500 and **0.822102** on A100. [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model vdo_svd_xt_1_1
```
