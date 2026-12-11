# MotionPro on MetaX C500

MotionPro animates a still image from a brush mask and pixel trajectories. It
generates a 16-frame clip at 8 fps. The first run downloads the checkpoint and
OpenCLIP encoder from Hugging Face. [MotionPro weights](https://huggingface.co/HiDream-ai/MotionPro/tree/8cbd7601e22b9468a000ce75eb5f60dbb29e77d1)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The trajectory
JSON contains `traj_key_points`, a list of tracks in pixel `[x, y]` coordinates.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/motionpro/run.sh \
  --image /assets/input.png --mask /assets/mask.png \
  --trajectories /assets/tracks.json --output-dir /outputs/motionpro --seed 42
```

## Evaluation

The [MC-Bench evaluation guide](../../../../evaluation/mcbench_mdvid/README.md)
exports the A100 image augmentation and runs the same 15 scenes on C500.
The MD-Vid score is the mean CoTracker trajectory error in pixels.
