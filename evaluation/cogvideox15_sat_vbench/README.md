# CogVideoX 1.5 SAT first-16-frame evaluation

Use the 15 square reference images and prompts from [VBench-I2V](../vbench_i2v/README.md) with seeds 42 through 56. Both platforms generate 768 × 768 videos at 16 fps. The evaluation keeps the 20-frame clips in `native_videos` and re-encodes frames 0 through 15 in `videos`. The reported proxy is the mean over ten VBench-I2V dimensions.

### A100

[Inference setup](../../tianyi/models/cogvideox15_5b_sat/README.md)

```sh
python3 -m evaluation.cogvideox15_sat_vbench.evaluate
```

### C500

[Inference setup](../../tianyi/platforms/MUXI_C500/cogvideox15_5b_sat/README.md)

```sh
python3 -m evaluation.cogvideox15_sat_vbench.evaluate_MUXIC500
```

The C500 runner scores the clips on CPU and writes `vbench_metrics.json` under `outputs/cogvideox15_5b_sat/vbench-i2v15-muxic500`.
