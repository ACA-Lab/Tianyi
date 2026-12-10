# MagicMotion

Run stage-2 image-to-video generation with a reference image, a color-coded trajectory video, and a prompt on one A100. The launcher uses the shared CUDA 12.4 image and downloads the MagicMotion and CogVideoX weights from Hugging Face.

Example inputs · [guided-mug.png](guided-mug.png) · [mug-trajectory.mp4](mug-trajectory.mp4)

```bash
bash tianyi/models/magicmotion/run.sh \
  --image /workspace/tianyi/models/magicmotion/guided-mug.png --trajectory /workspace/tianyi/models/magicmotion/mug-trajectory.mp4 \
  --prompt "A mug slides to the right." --output /outputs/magicmotion.mp4
```

See [MagicBench evaluation](../../../evaluation/magicmotion_magicbench/) for the 15-case benchmark and scoring commands.

[MagicMotion upstream](https://github.com/quanhaol/MagicMotion)
