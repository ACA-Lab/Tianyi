# FlashPortrait VBench

```bash
GPU_ID=0,1 python -m evaluation.flashportrait_vbench.evaluate
```

The evaluator downloads the author's case 1 and encodes the first 49 driving frames at 25 fps. The seed is 42. The inference exporter removes the reference frame, yielding a 48-frame clip for VBench. The score is the arithmetic mean of nine custom-input dimensions. The human-action judge requires a Kinetics label, which this case lacks.

The archived score is **0.7045482708912894** from one author clip. Use `--score-only` with an existing `generated.mp4` in the output directory to rerun the scoring.

## MUXI_C500

Set `MUXI_RENDER_DEVICES` to the two allocated render nodes, separated by a comma. From the repository root, run

```bash
python -m evaluation.flashportrait_vbench.evaluate_MUXIC500
```

The evaluator downloads the same case 1 inputs, generates the 48-frame clip on two C500 GPUs and scores the nine dimensions on CPU. It writes `generated.mp4` and `vbench_metrics.json` to `outputs/flashportrait/vbench-muxic500/`. Use `--score-only` to rescore that clip.
