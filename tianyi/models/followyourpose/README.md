# Follow-Your-Pose

Generate a 32-frame GIF from a skeleton video and text prompt. The A100 launcher uses the author's 512 × 512, 50-step DDIM configuration with guidance 12.5 and samples every fifth source frame. It downloads the pinned pose encoder, motion checkpoint and Stable Diffusion v1.4 components on first use. [Author implementation](https://github.com/mayuelala/FollowYourPose) · [Checkpoint](https://huggingface.co/YueMafighting/FollowYourPose_v1/tree/985a37e3a30eef69c3ed9be6eaef3b906f52003f)

## Inference

The pose video must contain at least 156 frames. Prepare the author's dance clip and run the model at 8 fps.

```bash
scripts/run_a100.sh a100-cu124-followyourpose-eval python -m evaluation.followyourpose_motion.evaluate prepare --work-dir /outputs/followyourpose
GPU_ID=0 tianyi/models/followyourpose/run.sh \
  --pose-video /outputs/followyourpose/vis_ikun_pose2.mov \
  --prompt "A person dancing on a beach" --seed 33 \
  --output /outputs/followyourpose/generated.gif
```

## Evaluation

The [motion test](../../../evaluation/followyourpose_motion/) compares motion speeds over the first seven frame pairs. The score is saved as `pearson_r` in `metrics.json`.

```bash
scripts/run_a100.sh a100-cu124-followyourpose-eval python -m evaluation.followyourpose_motion.evaluate score --work-dir /outputs/followyourpose
```
