# DimensionX

[DimensionX](https://github.com/wenqsun/DimensionX) generates a camera-orbit video from one image. This entry point uses the released orbit-left LoRA on CogVideoX-5B-I2V with one A100. Checkpoints download from Hugging Face.

## Inference

Example input · [input.png](input.png)

```bash
tianyi/models/dimensionx/run.sh \
  --image /workspace/tianyi/models/dimensionx/input.png --prompt "The camera orbits a ceramic mug." \
  --output /outputs/orbit.mp4
```

The default clip has 49 frames at 8 fps. The sampler uses 50 steps and dynamic guidance.

## Evaluation

```bash
python -m evaluation.dimensionx_neu3d.evaluate
```

The [Neu3D coffee-martini sequence](https://huggingface.co/datasets/2inf/Neural-3D-Video-Dataset)
supplies one input from cam01 and two held-out images from cam00. The one-clip
diagnostic uses seed 42, 9 frames and 10 steps. It compares decoded frames 0,
4 and 8 with the held-out images using [Inception-v3](https://download.pytorch.org/models/inception_v3_google-1a9a5a14.pth)
features. The unpaired KID was **0.916043**. The cameras and timestamps differ,
so this small sample cannot measure camera trajectory accuracy.
