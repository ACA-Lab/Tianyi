# LTX-Video 0.9.7 Pose IC-LoRA on Ascend 910B

Supply 33 RGB pose maps in filename order. The [workflow](../../../models/ltx097_pose_control/workflow.json) downloads the [pose adapter](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-pose-13b-0.9.7), 13B dev checkpoint and T5 encoder from Hugging Face. It generates a 576 × 320 clip at 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx097_pose_control/run.sh \
    --poses /workspace/tianyi/models/ltx097_pose_control/pose-guides \
    --prompt 'A dancer raises both arms in a public plaza.' --output /outputs/dance.mp4
```

The [DAVIS evaluation](../../../../evaluation/davis_pose/) downloads DAVIS 2017 and DWPose, then scores five frames in each of 15 clips. Mean pose similarity was **0.475993** on 910B and **0.494884** on A100.

```bash
python3 -m evaluation.davis_pose.evaluate_ascend910b --model ltx097_pose_control
```
