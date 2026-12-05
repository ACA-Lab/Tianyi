# MagicMotion

Run stage-2 image-to-video generation with a reference image, a color-coded trajectory video, and a prompt on one A100. The launcher uses the shared CUDA 12.4 image and downloads the MagicMotion and CogVideoX weights from Hugging Face.

```bash
bash tianyi/models/magicmotion/run.sh \
  --image /workspace/inputs/reference.png --trajectory /workspace/inputs/trajectory.mp4 \
  --prompt "A dog runs across the grass." --output /outputs/magicmotion.mp4
```

See [MagicBench evaluation](../../../evaluation/magicmotion_magicbench/) for the 15-case benchmark and scoring commands.

[MagicMotion upstream](https://github.com/quanhaol/MagicMotion)
