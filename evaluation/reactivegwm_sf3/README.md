# ReactiveGWM SF3 evaluation

Generate the six [author examples](https://github.com/YeyingLab/ReactiveGWM/tree/2d30f7a81507d9ba32edbbfadf412c77202a6280/inference/examples/SF3)
with the [C500 inference launcher](../../tianyi/platforms/MUXI_C500/reactivegwm_sf3/).
From the repository root, score the generated videos with the shared
VBench-I2V DINO subject judge.

```bash
python3 -m evaluation.reactivegwm_sf3.evaluate_MUXIC500
```

If you set `TIANYI_OUTPUT_DIR` during inference, pass that directory as
`--output-dir`. It contains `reference.png` and `00.mp4` through `05.mp4`.
The evaluation writes each clip's score and the six-clip mean to
`vbench_i2v_metrics.json`. The score measures subject appearance and
temporal consistency across the six examples.
