# FlashPortrait VBench

```bash
GPU_ID=0,1 python -m evaluation.flashportrait_vbench.evaluate
```

The evaluator downloads the author's case 1 and encodes the first 49 driving frames at 25 fps. The seed is 42. The inference exporter removes the reference frame, yielding a 48-frame clip for VBench. The score is the arithmetic mean of nine custom-input dimensions. The human-action judge requires a Kinetics label, which this case lacks.

The archived score is **0.7045482708912894** from one author clip. Use `--score-only` with an existing `generated.mp4` in the output directory to rerun the scoring.
