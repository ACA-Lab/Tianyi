# Remade Electrify on Ascend 910B

The [Electrify LoRA](https://huggingface.co/Remade-AI/Electrify) runs on
[Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[UMT5 encoder](https://huggingface.co/Comfy-Org/Wan-2.2). Each clip has 49 frames at 832 × 480 and 16 fps.

```sh
tianyi/platforms/Ascend_910B/remade_electrify/run.sh \
  --image /workspace/tianyi/models/remade_electrify/bear.jpg \
  --prompt "a brown bear in the water with a fish in its mouth" --seed 42 --output /outputs/electrify.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_electrify
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) prompts omit the trigger
`e13c7r1c electricity effect`. The ten-dimension mean was **0.859444** (A100 **0.854740**).
