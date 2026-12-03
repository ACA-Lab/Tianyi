# LTX-Video 0.9.7 Pose Control

M001121 animates a caption using 33 ordered RGB pose maps with the LTX-Video 13B dev base and the pose IC-LoRA at strength 1. One A100 generates 576 × 320 video at 24 fps with 30 Euler ancestral steps, CFG 3 and tiled CPU VAE decoding. Supply one PNG per frame in filename order. [Publisher’s model](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-pose-13b-0.9.7) · [Workflow](workflow.json)

```sh
bash tianyi/models/ltx097_pose_control/run.sh --poses /outputs/poses --prompt "A dancer twirls in a public plaza." --output /outputs/dance.mp4
python3 evaluation/davis_pose/evaluate.py --model ltx097_pose_control
```

Mean body-pose similarity was **0.494884** across 15 DAVIS validation windows. [Evaluation](../../../evaluation/davis_pose)
