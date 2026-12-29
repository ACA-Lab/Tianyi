# Remade Matrix Shot on Ascend 910B

The [Matrix Shot LoRA](https://huggingface.co/Remade-AI/matrix-shot/tree/f27f77c222c79eaf27096612e0b6c2dd336af044) runs on
[Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_matrix_shot/run.sh \
  --image /workspace/tianyi/models/remade_matrix_shot/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/matrix-shot.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_matrix_shot --expected-frames 33
```

On 15 [VBench I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs, the ten-dimension mean was **0.766707** (A100 **0.766780**). The original prompts omit the `b4ll3t t1m3 bullet time shot` trigger.
