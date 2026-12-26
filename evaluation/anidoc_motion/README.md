# AniDoc motion direction

The evaluation uses the author's sample4 reference drawing and driving clip with seed 42. [Author example](https://github.com/yihao-meng/AniDoc/tree/77e0696cea9df7bb1cd2c254ba21639d3a6ab8f8/data_test)

```bash
GPU_ID=0 scripts/run_a100.sh a100-cu124-anidoc \
  python -m evaluation.anidoc_motion.evaluate --work-dir /outputs/anidoc_motion
```

The scorer samples 14 evenly spaced frames from the driver and compares them by index with the 14 generated frames. It computes dense Farneback optical flow across adjacent frames. Each transition averages the flow direction cosines over pixels moving at least 0.5 pixels per frame in both clips. The mean over 12 valid transitions out of 13 was **0.607060** with seed 42 for both matching and diffusion. The score measures motion direction on this pair. Use `a100-cu124-py310-cpu` with `--score-only` to score an existing `sample4_sample4.mp4`.

## MetaX C500

Build the [shared C500 image](../../tianyi/platforms/MUXI_C500/README.md#setup)
and select a card. From the repository root, run

```sh
bash tianyi/platforms/MUXI_C500/anidoc/run.sh --evaluate --work-dir /outputs/anidoc_motion
```

This downloads the same reference pair and writes the video and
`motion_direction.json` to the work directory. Add `--score-only` to reuse
an existing video. On C500, 11 of 13 transitions had shared motion.
Their mean direction cosine was **0.628748**.
