# Remade Muscle on Ascend 910B

The [Muscle LoRA](https://huggingface.co/Remade-AI/Muscle/tree/d14dfcb644b12ddacd7d8cd2294572f41d537573) runs on
[Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_muscle/run.sh \
  --image /workspace/tianyi/models/remade_muscle/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/muscle.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_muscle --expected-frames 33
```

On 15 [VBench I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs, the ten-dimension mean was **0.784478** (A100 **0.784246**).
