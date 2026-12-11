# ChronoMagic-Bench CHScore on MetaX C500

CHScore uses CoTracker 2 to measure temporal coherence in a video. The launcher downloads the author's checkpoint and uses the same grid size of 30 and cut threshold of 0.1 as A100. [Author implementation](https://github.com/PKU-YuanGroup/ChronoMagic-Bench/tree/e6b75ffc53c20dfea9c1704024d5167845534b63)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. Put a video in the mounted output directory and run:

```bash
bash tianyi/platforms/MUXI_C500/chronomagic_chscore/run.sh \
  --videos /outputs/clip.mp4 --output /outputs/scores.json
```

The [VBench evaluation](../../../../evaluation/chronomagic_vbench/README.md) downloads 30 videos and compares CHScore rankings with human motion-smoothness preferences for 15 pairs.

```bash
python3 -m evaluation.chronomagic_vbench.evaluate_MUXIC500
```
