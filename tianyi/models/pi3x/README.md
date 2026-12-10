# Pi3X

Predict camera poses, dense point maps and confidence from an RGB sequence. The recorded configuration uses one A100, BF16 autocast and RGB input with the model's optional priors disabled. [Author implementation](https://github.com/yyfz/Pi3) · [Checkpoint and CC BY-NC 4.0 terms](https://huggingface.co/yyfz233/Pi3X/tree/bb1deea4d7423de5b30691739cb451a3f57dc1d5)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```bash
GPU_ID=0 tianyi/models/pi3x/run.sh \
  --images /workspace/tianyi/models/pi3x/kitchen-00.jpg /workspace/tianyi/models/pi3x/kitchen-08.jpg --output /outputs/pi3x/reconstruction.npz
```

The NPZ contains `camera_poses`, `points`, `local_points` and `conf`. See the [CO3D-10 evaluation](../../../evaluation/co3d10_pose/) for the frozen inputs and scoring.
