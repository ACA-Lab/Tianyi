# Remade Crash Zoom In on Ascend 910B

[Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1) and the [Crash Zoom In LoRA](https://huggingface.co/Remade-AI/Crash-zoom-in) generate 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_crash_zoom_in/run.sh \
  --image /workspace/tianyi/models/remade_crash_zoom_in/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/crash_zoom_in.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_crash_zoom_in
```

The 15 original [VBench I2V](../../../../evaluation/vbench_i2v/) prompts scored **0.779821** across ten dimensions (A100 **0.779499**).
