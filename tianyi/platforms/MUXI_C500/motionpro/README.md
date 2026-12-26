# MotionPro on MetaX C500

MotionPro animates a still image from a brush mask and pixel trajectories. It
generates a 16-frame clip at 8 fps. The first run downloads the checkpoint and
OpenCLIP encoder from Hugging Face. [MotionPro weights](https://huggingface.co/HiDream-ai/MotionPro/tree/8cbd7601e22b9468a000ce75eb5f60dbb29e77d1)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The trajectory
JSON contains `traj_key_points`, a list of tracks in pixel `[x, y]` coordinates.

Example inputs · [moving-mug.png](../../../models/motionpro/moving-mug.png) · [moving-mug-mask.png](../../../models/motionpro/moving-mug-mask.png) · [moving-mug-tracks.json](../../../models/motionpro/moving-mug-tracks.json)

```sh
bash tianyi/platforms/MUXI_C500/motionpro/run.sh \
  --image /workspace/tianyi/models/motionpro/moving-mug.png \
  --mask /workspace/tianyi/models/motionpro/moving-mug-mask.png \
  --trajectories /workspace/tianyi/models/motionpro/moving-mug-tracks.json \
  --output-dir /outputs/motionpro --seed 42
```

## Evaluation

MC-Bench measures trajectory error in pixels with CoTracker.

On A100, [export the augmentation tensors](../../../../evaluation/mcbench_mdvid/README.md)
for all 15 scenes. On the C500 host, point `TIANYI_OUTPUT_DIR` at that same
directory before running the evaluator.

```sh
bash tianyi/platforms/MUXI_C500/motionpro/run.sh \
  -m evaluation.mcbench_mdvid.evaluate_MUXIC500 --output-dir /outputs
```
