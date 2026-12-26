# LTX-Video 0.9.7 Pose Control on MetaX C500

The [pose IC-LoRA](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-pose-13b-0.9.7)
guides [LTX-Video 13B](https://huggingface.co/Lightricks/LTX-Video) with a
caption and a sequence of body poses. The [A100 workflow](../../../models/ltx097_pose_control/workflow.json)
uses 30 Euler ancestral steps, CFG 3, adapter strength 1 and tiled CPU VAE
decoding. It generates 33 frames at 576 × 320 and 24 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your allocated render node. Run from the
repository root. The first run downloads the weights from Hugging Face.

Example input · [pose-guides](../../../models/ltx097_pose_control/pose-guides/)

```sh
tianyi/platforms/MUXI_C500/ltx097_pose_control/run.sh \
  --poses /workspace/tianyi/models/ltx097_pose_control/pose-guides \
  --prompt 'A dancer raises both arms in a public plaza.' \
  --seed 1121 --output /outputs/dance.mp4
```

## Evaluation

The [DAVIS pose benchmark](../../../../evaluation/davis_pose/README.md)
extracts pose maps from 15 validation windows, generates one clip per
caption and compares body keypoints on five frames per clip.

```sh
python3 -m evaluation.davis_pose.evaluate_MUXIC500 --model ltx097_pose_control
```
