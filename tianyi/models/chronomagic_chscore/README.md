# ChronoMagic-Bench CHScore

Compute video temporal coherence with the author's CoTracker-based CHScore implementation. The launcher downloads the pinned CoTracker 2 checkpoint from Hugging Face. It uses the original grid size of 30 and the 0.1 cut threshold.

Example input · [road-motion.mp4](road-motion.mp4)

```bash
GPU_ID=0 tianyi/models/chronomagic_chscore/run.sh \
  --videos /workspace/tianyi/models/chronomagic_chscore/road-motion.mp4 --output /outputs/scores.json
```

The [evaluation](../../../evaluation/chronomagic_vbench/) compares CHScore with VBench motion-smoothness preferences. [ChronoMagic-Bench](https://github.com/PKU-YuanGroup/ChronoMagic-Bench/tree/e6b75ffc53c20dfea9c1704024d5167845534b63) · [Meta CoTracker](https://github.com/facebookresearch/co-tracker)

The image includes the [CoTracker 2 license](https://github.com/facebookresearch/co-tracker/blob/6d62d873faafec671d3eb2188424778f84104a66/LICENSE.md), CC BY-NC 4.0.
