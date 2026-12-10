# Remade Squish

Apply the adapter to Wan2.1 I2V 14B with the scaled FP8 checkpoint and center-cropped CLIP vision conditioning. The A100 workflow used 30 Euler steps with the simple schedule, CFG 6, shift 5 and LoRA strength 1. It encoded 33 frames at 480 × 320 and 8 fps. The author example used 49 frames at 832 × 480 and 16 fps. [Adapter](https://huggingface.co/Remade-AI/Squish/tree/1e0810850eac92c9a43cd7c7332df321f0d5bcc9) · [Workflow](../remade_wan_i2v.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_squish/run.sh --image /workspace/tianyi/models/remade_squish/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_squish/sample.mp4
```

Run `M001721-squish-i2v15-20261125` applied 480 LoRA pairs on one A100. Each of the 15 frozen reference images retained its original prompt, so the activation phrase `sq41sh squish effect` appeared in zero prompts. All 15 clips decoded. The ten-dimension VBench-I2V proxy mean was **0.7451595017739504**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_squish
```
