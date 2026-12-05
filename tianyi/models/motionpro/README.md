# MotionPro

Run on one A100 with the CUDA 12.4 image. The checkpoint and OpenCLIP encoder are downloaded from Hugging Face. The trajectory JSON contains `traj_key_points`, a list of tracks in pixel `[x, y]` coordinates.

```bash
tianyi/models/motionpro/run.sh --image outputs/input.png --mask outputs/mask.png \
  --trajectories outputs/tracks.json --output-dir outputs/motionpro
```

See [MC-Bench evaluation](../../../evaluation/mcbench_mdvid/) for the scored cases.
