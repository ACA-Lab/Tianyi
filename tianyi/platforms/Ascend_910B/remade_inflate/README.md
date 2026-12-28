# Remade Inflate on Ascend 910B

The [Inflate LoRA](https://huggingface.co/Remade-AI/Inflate) runs on [Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1). Each clip has 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_inflate/run.sh \
  --image /workspace/tianyi/models/remade_inflate/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/sample.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_inflate --expected-frames 33
```

[VBench I2V](../../../../evaluation/vbench_i2v/) averaged **0.784279** across ten dimensions on 15 image and prompt pairs (A100 **0.763297**).
