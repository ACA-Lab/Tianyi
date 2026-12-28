# Remade Deflate on Ascend 910B

[Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1) and the [Deflate LoRA](https://huggingface.co/Remade-AI/Deflate) generate 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_deflate/run.sh \
  --image /workspace/tianyi/models/remade_deflate/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/deflate.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_deflate
```

The 15 original [VBench I2V](../../../../evaluation/vbench_i2v/) prompts scored **0.765585** across ten dimensions (A100 **0.765290**).
