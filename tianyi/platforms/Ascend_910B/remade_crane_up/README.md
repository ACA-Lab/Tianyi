# Remade Crane Up on Ascend 910B

[Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1) and the [Crane Up LoRA](https://huggingface.co/Remade-AI/Crane_up) generate 49 frames at 832 × 480 and 16 fps.

```sh
tianyi/platforms/Ascend_910B/remade_crane_up/run.sh \
  --image /workspace/tianyi/models/remade_crane_up/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/crane_up.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_crane_up
```

The 15 original [VBench I2V](../../../../evaluation/vbench_i2v/) prompts scored **0.800492** across ten dimensions (A100 **0.798134**).
