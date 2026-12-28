# Remade Jungle on Ascend 910B

The [Jungle LoRA](https://huggingface.co/Remade-AI/Jungle) runs on
[Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 17 frames at 512 × 512 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_jungle/run.sh \
  --image /workspace/tianyi/models/remade_jungle/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/jungle.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_jungle
```

On 15 [VBench I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs, the ten-dimension mean was **0.779384** (A100 **0.778254**).
