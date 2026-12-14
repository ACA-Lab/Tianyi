# Follow-Your-Pose motion profile

This exploratory evaluation uses the author's 2024 demo track, one prompt and seed 42. It compares the timing of visible motion across the seven adjacent frame pairs. The source uses frames 0, 5, …, 35, with the same resize and center crop as inference. [Author demo](https://github.com/mayuelala/FollowYourPose/tree/d5834409e6b572af7a9ef91e009675e2147820e4/pose_example)

```bash
scripts/run_a100.sh a100-cu124-followyourpose-eval python -m evaluation.followyourpose_motion.evaluate prepare --work-dir /outputs/followyourpose
GPU_ID=0 tianyi/models/followyourpose/run.sh \
  --pose-video /outputs/followyourpose/vis_ikun_pose2.mov \
  --prompt "A person dancing on a beach" --seed 42 \
  --output /outputs/followyourpose/generated.gif
scripts/run_a100.sh a100-cu124-followyourpose-eval python -m evaluation.followyourpose_motion.evaluate score --work-dir /outputs/followyourpose
```

Scoring computes mean Farneback flow magnitude per second for each pair and reports Pearson correlation between the two speed profiles. The archived correlation was **0.24332763693856135**. The metric captures motion timing in this clip and does not measure keypoint accuracy.

## MetaX C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/followyourpose/README.md)
uses the original demo track and prompt with the [author's 32-frame settings](https://github.com/mayuelala/FollowYourPose/blob/d5834409e6b572af7a9ef91e009675e2147820e4/configs/pose_sample.yaml).
Run from the repository root.

```bash
python3 -m evaluation.followyourpose_motion.evaluate_MUXIC500
```

The command writes `generated.gif` and `metrics.json` to
`outputs/followyourpose/motion_muxic500/`. Use `--phase score` to rescore
the original GIF on CPU. The primary correlation (`primary_7.pearson_r`)
uses the first eight frames and the seven transitions defined above.
`diagnostic_31` covers all 32 frames of the same GIF.

For the 32-frame A100 reference, use a local copy of the
[A100 entry point](../../tianyi/models/followyourpose/infer.py) with
`video_length=32`, `num_inference_steps=50` and `--seed 33`. Keep FP32
weights, xFormers attention and `torch.backends.cuda.matmul.allow_tf32 = False`.
Both runs use Diffusers 0.11.1, Transformers 4.26.1, Accelerate 0.16.0
and ftfy 6.1.1. Load `tuneavideo/transformers426` before
`tuneavideo/diffusers011` in the A100 image to select Transformers 4.26.1.

Keep each `generated.gif` with its `vis_ikun_pose2.mov` in a separate
directory. Run the C500 command with `--phase score --output-dir PATH`
on each directory to compare the two 32-frame clips on the same CPU.
