# LTX-2 Pose Control on Ascend 910B

Put 33 pose maps in `outputs/guide/`, named `guide_000.png` through `guide_032.png`. The runner downloads the [Pose Control LoRA](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Pose-Control) and [base weights](../../../models/ltx2_pose_control/config.json).

```sh
bash tianyi/platforms/Ascend_910B/ltx2_pose_control/run.sh --guide-dir /outputs/guide \
  --prompt 'A man walks from left to right.' --output /outputs/generated.mp4
```

The [evaluation](../../../../evaluation/ltx_pose_alignment/) downloads [the author's walking clip](https://media.githubusercontent.com/media/Lightricks/ComfyUI-LTXVideo/ba2626426fb6b4255c92706c01ce31f5e795619d/example_workflows/ic_lora/man_walking.mp4), extracts 33 DWPose guides and measures joint alignment with OpenPose.

```sh
python3 -m evaluation.ltx_pose_alignment.evaluate_ascend910b
```
