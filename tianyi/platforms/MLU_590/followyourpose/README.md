# Follow-Your-Pose on MLU590

[Follow-Your-Pose](https://github.com/mayuelala/FollowYourPose) animates a text prompt
using a video of a skeleton. It reads every fifth frame and produces a 32-frame
512 × 512 GIF at 8 fps. The A100 and MLU590 runs use 50 DDIM steps and guidance 12.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once.
Put the [sample pose video](https://raw.githubusercontent.com/mayuelala/FollowYourPose/d5834409e6b572af7a9ef91e009675e2147820e4/pose_example/vis_ikun_pose2.mov)
in `outputs/`. The launcher downloads the [weights](https://huggingface.co/YueMafighting/FollowYourPose_v1)
on the first run.

```sh
bash tianyi/platforms/MLU_590/followyourpose/run.sh \
    --pose-video /outputs/vis_ikun_pose2.mov --prompt 'A person dancing on a beach' \
    --seed 33 --output /outputs/generated.gif
```

## Evaluation

The [motion test](../../../../evaluation/followyourpose_motion/README.md) uses one
pose track and one prompt. It compares the speed of motion across the first seven
frame pairs and writes the Pearson correlation to `metrics.json`.

```sh
python3 evaluation/followyourpose_motion/evaluate_MLU590.py --model followyourpose
```
