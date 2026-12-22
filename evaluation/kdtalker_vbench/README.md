# KDTalker VBench

The evaluation uses the author's Ben Cardin portrait and driving audio to render one 512 × 512 clip of 200 frames at 25 fps. The original run used 50 diffusion steps and left the seed unset. The text description goes only to VBench. [Author fixtures](https://github.com/chaolongy/KDTalker/tree/f78bf4c9c48d5ee639f45249be86977f7ef5a8dd/example)

```bash
GPU_ID=0 python3 evaluation/kdtalker_vbench/evaluate.py
```

The CPU evaluator averages the nine VBench 0.1.5 custom-input dimensions available for this clip. The source provides no Kinetics label for the human-action judge. The archived score was **0.6046442793917737**. Pass `--score-only --output-dir <directory>` to score an existing `generated.mp4`.

## MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/kdtalker/README.md)
uses the revised A100 example with seed 42 and 50 DDIM steps per chunk.
It pairs the base image of `id0888` from [willalexm’s Synthetic Identity Faces](https://huggingface.co/datasets/willalexm/synthetic-identity-faces)
with the first eight seconds of [LibriSpeech test-clean](https://www.openslr.org/12/)
utterance `2094-142345-0001` (© 2014 Vassil Panayotov). Both datasets
use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```sh
python3 -m evaluation.kdtalker_vbench.evaluate_MUXIC500
```

The CPU evaluator scores one 200-frame clip at 25 fps. The nine visual
dimensions include a zero for dynamic degree and exclude human action
because the clip has no action label. The mean was 0.590204 on A100 and
0.591435 on C500. This score measures visual quality only. Pass
`--score-only` to reuse `generated.mp4` in the output directory.

### Compare the same clip on A100

Copy `portrait.png` and `driving.wav` from the C500 run in
`outputs/kdtalker/vbench-muxic500/` to `outputs/kdtalker/paired-a100/` on
the A100 host. The patch sets seed 42 inside the temporary container.
Use `--score-only` to keep the synthetic inputs and score the new clip.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/kdtalker/paired-a100" \
  bash scripts/run_a100.sh a100-cu124-kdtalker bash -ec '
    patch -p1 --fuzz=0 -d "$TIANYI_KDTALKER_SOURCE" < dockerfiles/kdtalker-muxic500.patch
    python -m tianyi.models.kdtalker.infer \
      --portrait /outputs/portrait.png --audio /outputs/driving.wav \
      --output /outputs/generated.mp4
  '
python3 -m evaluation.kdtalker_vbench.evaluate --score-only \
  --output-dir outputs/kdtalker/paired-a100
```
