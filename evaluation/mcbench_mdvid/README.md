# MC-Bench MD-Vid

Evaluate MotionPro on the 15 archived MC-Bench scenes. The script downloads the official inputs and CoTracker checkpoint, generates 16 frames per scene and writes the per-scene distances and mean to `metrics.json`. Lower MD-Vid is better.

```bash
scripts/run_a100.sh a100-cu124-motionpro python -m evaluation.mcbench_mdvid.evaluate \
  --output-dir outputs/mcbench_mdvid
```

The archived mean is 6.826238 pixels. Use `--skip-generation` to score predictions already in the output directory.
