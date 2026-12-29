# Mochi 1 Transformer 42 on Ascend 910B

The runner downloads the [42-layer transformer](https://huggingface.co/NimVideo/mochi-1-transformer-42) and [FastMochi components](https://huggingface.co/FastVideo/FastMochi-diffusers). It generates 85 frames at 848 × 480 and 30 fps in 64 steps.

```bash
bash tianyi/platforms/Ascend_910B/mochi_1_transformer_42/run.sh \
    --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimming.mp4
```

The 15 [VBench T2V](../../../../evaluation/vbench_t2v/) clips scored **0.595862** across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model mochi_1_transformer_42
```
