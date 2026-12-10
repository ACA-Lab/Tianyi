# LTX-2 19B Pose Control

Generate a 576 × 320, 33-frame video at 24 fps on one A100 from numbered
pose guides. The workflow uses the FP8 base, the Pose-Control IC-LoRA at
strength 1, 50 Euler steps and CFG 4.
[Model card](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Pose-Control)

Example input · [pose-guides](pose-guides/)

```sh
bash tianyi/models/ltx2_pose_control/run.sh --guide-dir /workspace/tianyi/models/ltx2_pose_control/pose-guides \
  --prompt 'A person slowly raises both arms' \
  --seed 42 --output /outputs/generated.mp4
```

The guide directory contains `guide_000.png` through `guide_032.png`.
[Pose alignment evaluation](../../../evaluation/ltx_pose_alignment/)
