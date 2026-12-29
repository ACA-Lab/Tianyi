# Remade Kissing on Ascend 910B

The [Kissing LoRA](https://huggingface.co/Remade-AI/kissing/tree/32dafdc694b3534b5ff36edb1fb70e95ede3cec6) runs on
[Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 49 frames at 832 × 480 and 16 fps.

```sh
tianyi/platforms/Ascend_910B/remade_kissing/run.sh \
  --image /workspace/tianyi/models/remade_kissing/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/kissing.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_kissing
```

On 15 [VBench I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs, the ten-dimension mean was **0.823312** (A100 **0.821190**). The original prompts omit the `k144ing kissing` trigger.
