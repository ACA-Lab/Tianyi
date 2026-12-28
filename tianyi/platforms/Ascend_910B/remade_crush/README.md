# Remade Crush on Ascend 910B

[Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1) and the [Crush LoRA](https://huggingface.co/Remade-AI/Crush) generate 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_crush/run.sh \
  --image /workspace/tianyi/models/remade_crush/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/crush.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_crush
```

The 15 original [VBench I2V](../../../../evaluation/vbench_i2v/) prompts scored **0.761797** across ten dimensions (A100 **0.760910**).
