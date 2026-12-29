# Remade Rotate on Ascend 910B

The [Rotate LoRA](https://huggingface.co/Remade-AI/Rotate) runs on [Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1). Each clip has 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_rotate/run.sh \
  --image /workspace/tianyi/models/remade_rotate/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_rotate --expected-frames 33
```

The 15 [VBench I2V prompts](../../../../evaluation/vbench_i2v/) omit the `r0t4tion 360 degrees rotation` trigger. The ten-dimension mean was **0.800361** on 910B and **0.819724** on A100.
