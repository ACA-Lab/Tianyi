# Remade Super Saiyan on Ascend 910B

The [Super Saiyan LoRA](https://huggingface.co/Remade-AI/Super-Saiyan/tree/7d46ada8aaf5be1ec4a3b59910bfd67545ae8035) runs on
[Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 33 frames at 480 × 320 and 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_super_saiyan/run.sh \
  --image /workspace/tianyi/models/remade_super_saiyan/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/super_saiyan.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_super_saiyan --expected-frames 33
```

We kept the 15 original [VBench I2V](../../../../evaluation/vbench_i2v/) prompts without adding the LoRA trigger.
The mean across ten dimensions was **0.758683** (A100 **0.777975**).
