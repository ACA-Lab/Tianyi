# Follow-Your-Pose on MetaX C500

Follow-Your-Pose turns a pose video and text prompt into an animation.
It samples 32 poses five frames apart and generates a 512 × 512 GIF
at 8 fps. The [author configuration](https://github.com/mayuelala/FollowYourPose/blob/d5834409e6b572af7a9ef91e009675e2147820e4/configs/pose_sample.yaml)
uses 50 DDIM steps, guidance 12.5 and seed 33.

## Inference

Build the [C500 image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
[FollowYourPose v1](https://huggingface.co/YueMafighting/FollowYourPose_v1/tree/985a37e3a30eef69c3ed9be6eaef3b906f52003f)
from Hugging Face. Supply a pose video with at least 156 frames.

```bash
TIANYI_ASSET_DIR=/path/to/poses bash tianyi/platforms/MUXI_C500/followyourpose/run.sh \
  --pose-video /assets/pose.mov --prompt 'A person dancing on a beach' \
  --seed 33 --output /outputs/followyourpose/example.gif
```

Inference runs in FP32. The C500 uses chunked PyTorch attention for the
spatial layers and keeps the original temporal attention.

## Evaluation

The [motion profile evaluation](../../../../evaluation/followyourpose_motion/README.md#metax-c500)
downloads the author's demo track and compares motion speeds between
adjacent frames.

```bash
python3 -m evaluation.followyourpose_motion.evaluate_MUXIC500
```

Use the [32-frame A100 comparison](../../../../evaluation/followyourpose_motion/README.md#a100-comparison-at-32-frames)
to match the C500 sampler. The standalone A100 example generates eight frames.
