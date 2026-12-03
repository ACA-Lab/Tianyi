# Follow-Your-Pose

Generate an eight-frame GIF from a skeleton video and text prompt. The A100 launcher uses the author's 512 × 512, 25-step DDIM configuration and samples every fifth source frame. It downloads the pinned pose encoder, motion checkpoint and Stable Diffusion v1.4 components on first use. [Author implementation](https://github.com/mayuelala/FollowYourPose) · [Checkpoint](https://huggingface.co/YueMafighting/FollowYourPose_v1/tree/985a37e3a30eef69c3ed9be6eaef3b906f52003f)

```bash
GPU_ID=0 tianyi/models/followyourpose/run.sh \
  --pose-video /outputs/pose.mov --prompt "A person dancing on a beach" \
  --seed 42 --output /outputs/pose_video.gif
```

See the [motion-profile evaluation](../../../evaluation/followyourpose_motion/) for the author fixture and scoring.
