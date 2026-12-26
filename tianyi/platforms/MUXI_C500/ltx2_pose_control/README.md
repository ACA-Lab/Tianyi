# LTX-2 19B Pose Control on MetaX C500

LTX-2 19B Pose Control generates a short video from a text prompt and a
sequence of pose maps. The workflow loads the FP8 base and the Pose-Control
IC-LoRA from Hugging Face and generates 33 frames at 576 × 320 and 24 fps
using 50 Euler steps and CFG 4.
[Model card](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Pose-Control)

Follow the [C500 setup](../README.md#setup).

Example input · [pose-guides](../../../models/ltx2_pose_control/pose-guides/)

```sh
bash tianyi/platforms/MUXI_C500/ltx2_pose_control/run.sh \
  --guide-dir /workspace/tianyi/models/ltx2_pose_control/pose-guides \
  --prompt 'A person slowly raises both arms' \
  --seed 42 --output /outputs/generated.mp4
```

## Evaluation

The [pose alignment evaluation](../../../../evaluation/ltx_pose_alignment/)
downloads the author's walking clip, generates its pose guides, and compares
the generated video's body keypoints against the control sequence.

Use `--score-only` to reuse the generated video and prepared pose guides.

```sh
python3 evaluation/ltx_pose_alignment/evaluate_MUXIC500.py
```
