# KDTalker VBench

The evaluation uses the author's Ben Cardin portrait and driving audio to render one 512 × 512 clip of 200 frames at 25 fps. The original run used 50 diffusion steps and left the seed unset. The text description goes only to VBench. [Author fixtures](https://github.com/chaolongy/KDTalker/tree/f78bf4c9c48d5ee639f45249be86977f7ef5a8dd/example)

```bash
GPU_ID=0 python3 evaluation/kdtalker_vbench/evaluate.py
```

The CPU evaluator averages the nine VBench 0.1.5 custom-input dimensions available for this clip. The source provides no Kinetics label for the human-action judge. The archived score was **0.6046442793917737**. Pass `--score-only --output-dir <directory>` to score an existing `generated.mp4`.
