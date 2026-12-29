# Remade Painting on Ascend 910B

The [Painting LoRA](https://huggingface.co/Remade-AI/Painting/tree/816525eec7e1681da436378c04cfa1a44e6b24f7) runs on
[Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_painting/run.sh \
  --image /workspace/tianyi/models/remade_painting/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/painting.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_painting --expected-frames 33
```

On 15 [VBench I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs, the ten-dimension mean was **0.783652** (A100 **0.803287**).
