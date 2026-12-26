# Stable Video Diffusion XT 1.1 TensorRT export on MetaX C500

SVD-XT animates a single image without a text prompt. C500 runs the
optimized temporal UNet graph with PyTorch kernels and uses the same
CLIP image encoder, Euler scheduler and temporal VAE as A100.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated render node. The first run fetches
the [UNet export](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1-tensorrt)
from Hugging Face and the [framework components](https://modelscope.cn/models/stabilityai/stable-video-diffusion-img2vid-xt-1-1)
from ModelScope.

Example input · [bench.jpg](../../../models/stable_video_diffusion_xt_tensorrt/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/stable_video_diffusion_xt_tensorrt/run.sh \
  --image /workspace/tianyi/models/stable_video_diffusion_xt_tensorrt/bench.jpg \
  --seed 42 --output /outputs/svd.mp4
```

The [A100 configuration](../../../models/stable_video_diffusion_xt_tensorrt/config.json)
uses 25 Euler steps, guidance from 1 to 3, motion bucket 127 and noise
augmentation 0.02. The model takes 7 fps as conditioning and writes
25 frames at 640 × 384 and 10 fps.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 images
with seeds 42–56. The ten-dimension mean was **0.773247** on C500 and
**0.774963** on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model stable_video_diffusion_xt_tensorrt
```
