# KDTalker VBench

A100, MLU590 and MetaX C500 use the same two inputs from the December 17 run.
The portrait is the base image of `id0888` from
[willalexm’s Synthetic Identity Faces](https://huggingface.co/datasets/willalexm/synthetic-identity-faces/tree/871946d0dfd1fb9a1ff82df644d3729386fb68a8).
The speech is the first eight seconds of
[LibriSpeech test-clean](https://www.openslr.org/12/) utterance
`2094-142345-0001` (© 2014 Vassil Panayotov).
Both datasets use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

For offline runs, put these two files in one directory on the host.
The runner checks both SHA-256 digests before starting inference.

| File | SHA-256 |
| --- | --- |
| `id0888.png` | `5b42a9f94f4764872657213d866effa1416e12edc26363a09798d5e93bda3ce9` |
| `2094-142345-0001.wav` | `61fe7a23faff42ade8caec969a826f55de1e6684cbbf64124f5470a36983c2c7` |

Run the command for your device from the repository root.

```sh
export TIANYI_KDTALKER_INPUTS=/path/to/inputs

# A100
GPU_ID=0 python3 -m evaluation.kdtalker_vbench.evaluate

# MLU590
python3 -m evaluation.kdtalker_vbench.evaluate_MLU590 --model kdtalker

# MetaX C500
python3 -m evaluation.kdtalker_vbench.evaluate_MUXIC500
```

With the variable unset, the shared preparation routine extracts the portrait
and speech from the original datasets and verifies the portrait and all
128,000 PCM samples. It uses PyArrow, Hugging Face Hub, PyTorch and SoundFile
on the host for A100 and MLU590, and in the CPU container for C500.

Each run renders one 512 × 512 clip of 200 frames at 25 fps with 50 DDIM
steps per chunk. The CPU evaluator averages nine VBench visual dimensions.
It omits human action because the clip has no action label. The original
description is used only for scoring. Pass `--score-only --output-dir <directory>`
to score an existing `generated.mp4`.
