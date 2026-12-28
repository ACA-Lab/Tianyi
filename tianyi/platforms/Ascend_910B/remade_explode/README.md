# Remade Explode on Ascend 910B

The [Explode LoRA](https://huggingface.co/Remade-AI/Explode) runs on
[Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 49 frames at 832 × 480 and 16 fps.

```sh
tianyi/platforms/Ascend_910B/remade_explode/run.sh \
  --image /workspace/tianyi/models/remade_explode/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/explode.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_explode
```

On 15 [VBench I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs, the ten-dimension mean was **0.838028** (A100 **0.814171**).
