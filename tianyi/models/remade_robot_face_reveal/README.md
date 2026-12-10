# Remade Robot Face Reveal

Apply the adapter to Wan2.1 I2V 14B with the scaled FP8 checkpoint and center-cropped CLIP vision conditioning. The A100 workflow used 30 Euler steps with the simple schedule, CFG 6, shift 5 and LoRA strength 1. It encoded 33 frames at 480 × 320 and 8 fps. The author specifies a BF16 base. This run used its scaled FP8 variant. [Adapter](https://huggingface.co/Remade-AI/Robot-Face-Reveal/tree/5fdcf9c3b1ee3db52f5c9aaa7ce71c5b9b840bf3) · [Workflow](../remade_wan_i2v.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_robot_face_reveal/run.sh --image /workspace/tianyi/models/remade_robot_face_reveal/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_robot_face_reveal/sample.mp4
```

Run `M001719-robot-face-reveal-i2v15-20261125` applied 480 LoRA pairs on one A100. Each of the 15 frozen reference images retained its original prompt, so the activation phrase `r8b8t1c robotic face reveal` appeared in zero prompts. All 15 clips decoded. The ten-dimension VBench-I2V proxy mean was **0.7870932785052402**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_robot_face_reveal
```
