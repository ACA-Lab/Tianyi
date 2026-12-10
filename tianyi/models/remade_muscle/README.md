# Remade Muscle

Apply the adapter to Wan2.1 I2V 14B with the scaled FP8 checkpoint and center-cropped CLIP vision conditioning. The A100 workflow used 30 Euler steps with the simple schedule, CFG 6, shift 5 and LoRA strength 1. It encoded 33 frames at 480 × 320 and 8 fps. The author specifies a BF16 base. This run used its scaled FP8 variant. [Adapter](https://huggingface.co/Remade-AI/Muscle/tree/d14dfcb644b12ddacd7d8cd2294572f41d537573) · [Workflow](../remade_wan_i2v.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_muscle/run.sh --image /workspace/tianyi/models/remade_muscle/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_muscle/sample.mp4
```

Run `M001714-muscle-i2v15-20261125` applied 480 LoRA pairs on one A100. Each of the 15 frozen reference images retained its original prompt, so the activation phrase `t2k1s takes off clothes revealing a lean muscular body and shows off muscles` appeared in zero prompts. All 15 clips decoded. The ten-dimension VBench-I2V proxy mean was **0.784246096013827**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_muscle
```
