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

### A100 comparison at 32 frames

Both hosts use 50 DDIM steps, guidance 12.5 and seed 33. After the C500
run, copy its input and the matching Accelerate 0.16.0 and ftfy 6.1.1
packages into a separate directory for A100.

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs/followyourpose" bash scripts/run_muxic500.sh --cpu --bash -c '
  mkdir -p /outputs/motion_a100/deps &&
  cp /outputs/motion_muxic500/vis_ikun_pose2.mov /outputs/motion_a100/ &&
  cp -r /opt/tianyi/followyourpose/{accelerate,ftfy,wcwidth}* /outputs/motion_a100/deps/
'
```

On the A100 host, place `motion_a100` under `outputs/followyourpose` and
set `GPU_ID` to the assigned card. This command uses xFormers with
Transformers 4.26.1 and Diffusers 0.11.1.

```bash
TIANYI_OUTPUT_DIR="$PWD/outputs/followyourpose/motion_a100" \
  bash scripts/run_a100.sh a100-cu124-followyourpose bash -c '
    export PYTHONPATH="/outputs/deps:/opt/tianyi/tuneavideo/transformers426:$PYTHONPATH"
    exec python -m tianyi.platforms.MUXI_C500.followyourpose.infer --xformers \
      --pose-video /outputs/vis_ikun_pose2.mov --prompt "A person dancing on a beach" \
      --seed 33 --output /outputs/generated.gif
  '
```

Return the A100 GIF to its directory on the C500 host. Score both GIFs
with the same CPU evaluator and compare `primary_7.pearson_r` in the two
`metrics.json` files.

```bash
for run in motion_a100 motion_muxic500; do
  python3 -m evaluation.followyourpose_motion.evaluate_MUXIC500 \
    --phase score --output-dir "outputs/followyourpose/$run"
done
```
