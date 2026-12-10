# Remade Crash Zoom In

Apply the adapter to Wan2.1 I2V 14B with the scaled FP8 checkpoint and center-cropped CLIP vision conditioning. The A100 workflow used 30 Euler steps with the simple schedule, CFG 6, shift 5 and LoRA strength 1. It encoded 33 frames at 480 × 320 and 8 fps. The author example used 49 frames at 832 × 480 and 16 fps. [Adapter](https://huggingface.co/Remade-AI/Crash-zoom-in/tree/96f8f59bfca64313ad16d7753e78a6b0bda67941) · [Workflow](../remade_wan_i2v.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_crash_zoom_in/run.sh --image /workspace/tianyi/models/remade_crash_zoom_in/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_crash_zoom_in/sample.mp4
```

Run `M001696-crashzoom-i2v15-20261125` applied 480 LoRA pairs on one A100. Each of the 15 frozen reference images retained its original prompt, so the activation phrase `cr34sh` appeared in zero prompts. All 15 clips decoded. The ten-dimension VBench-I2V proxy mean was **0.7794990895402162**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_crash_zoom_in
```
