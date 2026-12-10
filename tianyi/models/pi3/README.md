# Pi3

Predict camera poses, dense point maps and confidence from a sequence of RGB images. The launcher uses one A100 with BF16 autocast and downloads the pinned checkpoint from Hugging Face. [Author implementation](https://github.com/yyfz/Pi3) · [Checkpoint](https://huggingface.co/yyfz233/Pi3/tree/ae722e7039287d0c8fde9f11f197f804f44b510c)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```bash
GPU_ID=0 tianyi/models/pi3/run.sh \
  --images /workspace/tianyi/models/pi3/kitchen-00.jpg /workspace/tianyi/models/pi3/kitchen-08.jpg --output /outputs/pi3/reconstruction.npz
```

The NPZ contains `camera_poses`, `points`, `local_points` and `conf`. See the [CO3D-10 evaluation](../../../evaluation/co3d10_pose/) for the camera-pose benchmark.
