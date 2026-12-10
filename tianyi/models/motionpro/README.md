# MotionPro

Run on one A100 with the CUDA 12.4 image. The checkpoint and OpenCLIP encoder are downloaded from Hugging Face. The trajectory JSON contains `traj_key_points`, a list of tracks in pixel `[x, y]` coordinates.

Example inputs · [moving-mug.png](moving-mug.png) · [moving-mug-mask.png](moving-mug-mask.png) · [moving-mug-tracks.json](moving-mug-tracks.json)

```bash
tianyi/models/motionpro/run.sh --image /workspace/tianyi/models/motionpro/moving-mug.png --mask /workspace/tianyi/models/motionpro/moving-mug-mask.png \
  --trajectories /workspace/tianyi/models/motionpro/moving-mug-tracks.json --output-dir outputs/motionpro
```

See [MC-Bench evaluation](../../../evaluation/mcbench_mdvid/) for the scored cases.
