# KDTalker VBench

The portrait is the base image of `id0888` from
[willalexm’s Synthetic Identity Faces](https://huggingface.co/datasets/willalexm/synthetic-identity-faces/tree/871946d0dfd1fb9a1ff82df644d3729386fb68a8).
The speech is the first eight seconds of
[LibriSpeech test-clean](https://www.openslr.org/12/) utterance
`2094-142345-0001` (© 2014 Vassil Panayotov).
Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The evaluator downloads both datasets on first use. For offline runs, put
`id0888.png` and `2094-142345-0001.wav` in one directory and set
`TIANYI_KDTALKER_INPUTS` to its path.

Run the command for your device from the repository root.

```sh
# A100
GPU_ID=0 python3 -m evaluation.kdtalker_vbench.evaluate

# MLU590
python3 -m evaluation.kdtalker_vbench.evaluate_MLU590 --model kdtalker

# MetaX C500
python3 -m evaluation.kdtalker_vbench.evaluate_MUXIC500
```

Each run renders one 512 × 512 clip of 200 frames at 25 fps with 50 DDIM
steps per chunk. The CPU evaluator averages nine VBench visual dimensions.
It omits human action because the clip has no action label. The original
description is used only for scoring. Pass `--score-only --output-dir <directory>`
to score an existing `generated.mp4`.
