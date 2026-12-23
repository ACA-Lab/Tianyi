# Follow-Your-Pose motion profile

This exploratory evaluation uses the author's 2024 demo track, one prompt and seed 33. It compares the timing of visible motion across the first seven adjacent frame pairs. Generation uses frames 0, 5, …, 155, with the same resize and center crop as inference. [Author demo](https://github.com/mayuelala/FollowYourPose/tree/d5834409e6b572af7a9ef91e009675e2147820e4/pose_example)

```bash
scripts/run_a100.sh a100-cu124-followyourpose-eval python -m evaluation.followyourpose_motion.evaluate prepare --work-dir /outputs/followyourpose
GPU_ID=0 tianyi/models/followyourpose/run.sh \
  --pose-video /outputs/followyourpose/vis_ikun_pose2.mov \
  --prompt "A person dancing on a beach" --seed 33 \
  --output /outputs/followyourpose/generated.gif
scripts/run_a100.sh a100-cu124-followyourpose-eval python -m evaluation.followyourpose_motion.evaluate score --work-dir /outputs/followyourpose
```

Scoring computes mean Farneback flow magnitude per second for each pair and reports Pearson correlation between the two speed profiles. Only frames 0 through 7 of the 32-frame GIF contribute to the score. The metric captures motion timing in this clip and does not measure keypoint accuracy.
