# Remade 360 Orbit

Generate a 33-frame orbit shot at 480 × 320 and 8 fps on one 910B. The runner downloads [Wan2.1](https://huggingface.co/Comfy-Org/Wan-2.1) and the [360 Orbit LoRA](https://huggingface.co/Remade-AI/360-Orbit).

```bash
bash tianyi/platforms/Ascend_910B/remade_360_orbit/run.sh \
    --image /workspace/tianyi/models/remade_360_orbit/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/orbit.mp4
```

The [VBench I2V](../../../../evaluation/vbench_i2v/) proxy uses the 15 original prompts without adding the LoRA trigger.

```bash
python -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_360_orbit
```
