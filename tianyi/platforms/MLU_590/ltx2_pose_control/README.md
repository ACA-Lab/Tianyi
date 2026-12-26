# LTX-2 19B Pose Control on MLU590

The [Pose Control IC-LoRA](https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Pose-Control)
uses a sequence of skeleton maps to guide the subject's movement.
The runner downloads the FP8 base, Gemma encoder and pose adapter from
Hugging Face. Sampling runs on one MLU with 50 Euler steps and CFG 4.
The VAE decodes the 33 frames on CPU, as in the A100 workflow.

The output is a 576 × 320 video at 24 fps.

Example input · [pose-guides](../../../models/ltx2_pose_control/pose-guides/)

```sh
bash tianyi/platforms/MLU_590/ltx2_pose_control/run.sh \
  --guide-dir /workspace/tianyi/models/ltx2_pose_control/pose-guides --seed 42 \
  --prompt 'A person slowly raises both arms' \
  --output /outputs/generated.mp4
```

The [pose evaluation](../../../../evaluation/ltx_pose_alignment/README.md)
runs DWPose on the author's walking clip, generates a video and compares
OpenPose body keypoints with the original poses. PCK@0.10 counts visible
joints within 10% of the subject's bounding-box diagonal. Use
`--score-only` to score the saved video and guides again.

```sh
python3 evaluation/ltx_pose_alignment/evaluate_MLU590.py --model ltx2_pose_control
```
