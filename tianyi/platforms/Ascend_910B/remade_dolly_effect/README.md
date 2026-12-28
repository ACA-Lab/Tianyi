# Remade Dolly Effect on Ascend 910B

[Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1) and the [Dolly Effect LoRA](https://huggingface.co/Remade-AI/Dolly-Effect) generate 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_dolly_effect/run.sh \
  --image /workspace/tianyi/models/remade_dolly_effect/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/dolly.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_dolly_effect --expected-frames 33
```

The 15 original [VBench I2V](../../../../evaluation/vbench_i2v/) prompts scored **0.781183** across ten dimensions (A100 **0.799705**).
