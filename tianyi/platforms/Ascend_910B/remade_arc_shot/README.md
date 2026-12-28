# Remade Arc Shot on Ascend 910B

The runner downloads [Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1), the [text encoder](https://huggingface.co/Comfy-Org/Wan-2.2) and the [Arc Shot LoRA](https://huggingface.co/Remade-AI/Arc_shot). It generates 49 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/remade_arc_shot/run.sh \
    --image /workspace/tianyi/models/remade_arc_shot/bear.jpg \
    --prompt "a brown bear in the water with a fish in its mouth" \
    --seed 42 --output /outputs/arc.mp4
```

Evaluate the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) prompts as written, without adding `34Ar2c`.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_arc_shot
```
