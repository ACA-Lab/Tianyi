# DimensionX

[DimensionX](https://github.com/wenqsun/DimensionX) generates a camera-orbit video from one image. This entry point uses the released orbit-left LoRA on CogVideoX-5B-I2V with one A100. Checkpoints download from Hugging Face.

```bash
tianyi/models/dimensionx/run.sh \
  --image /outputs/input.jpg --prompt 'A coffee martini being prepared' \
  --output /outputs/orbit.mp4

python -m evaluation.dimensionx_neu3d.evaluate
```

The evaluation uses the archived one-clip diagnostic on the [Neu3D coffee-martini sequence](https://huggingface.co/datasets/2inf/Neural-3D-Video-Dataset). It runs the 9-frame, 10-step recipe and computes unpaired polynomial KID from three decoded frames and two held-out camera images. The archived KID was **0.9160427024238436**. The small proxy measures image distributions across different cameras and times.
